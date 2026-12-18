import asyncio  # Swapped to native asyncio for foolproof Pyright typing
import json
import logging
import os
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from database.note_engram_repository import NoteEngramRepository
from features.analysis.api import routes as routes_analysis
from features.bubbles.api import routes as routes_bubble
from features.chat.api import routes as routes_chat
from features.engrams.api import routes as routes_engrams
from features.worker import start_workers
from features.filesystem.paths import CerebrumPaths
from features.knowledgebase.api import routes as routes_knowledgebase
from features.knowledgebase.repository.file_chunk_registry import FileChunkRegisterInator
from features.knowledgebase.repository.file_registry import FileRegisterInator
from features.notes.repository.note_chunk_registry import NoteChunkRegisterInator
from features.notes.service.chunking_queue import file_processing_queue
from features.ollama_compat.ollama_parser_inator import OllamaManifestGenerator
from features.study_planner.api import routes as routes_study_plan
from features.study_planner.repository import StudyPlanRegisterInator
from features.suggested_reading.api import routes as routes_suggested_reading
from features.sync.api import routes as routes_sync
from features.user.api import routes as routes_user
from features.user.api import routes_org
from features.user.auth.daemon_auth_inator import get_or_create_daemon_key
from features.user.middleware.daemon_auth_middleware import DaemonAuthMiddleware
from features.user.service.config import ConfigManager

config_manager = ConfigManager()
logging.getLogger("watchfiles.main").setLevel(logging.WARNING)

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8742


def _sync_manifest_worker():
    """
    Synchronous worker executing standard operations.
    Isolated here to be cleanly called inside the async thread pool.
    """
    manifest_path = CerebrumPaths().config_root_dir() / "models_manifest.json"

    if not manifest_path.exists():
        print("'models_manifest.json' not found! Initializing scraping routine...")
        try:
            engine = OllamaManifestGenerator()

            # Executing your synchronous catalog builder without 'await' conflict
            manifest_data = engine.build_master_manifest()

            # Ensure directories exist and dump data using standard library I/O
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            with open(manifest_path, "w") as f:
                json.dump(manifest_data, f, indent=4)

            print(f" Success! Master manifest baked to disk at: {manifest_path}")
        except OSError as e:
            print(f"System Error: Failed to write manifest file to disk; {e}")
        except Exception as e:
            print(f" Failed to auto-generate models manifest on daemon boot: {e}")
    else:
        print(" Master models manifest confirmed on disk. Skipping scrape.")


async def _await_cancelled(task: asyncio.Task) -> None:
    try:
        await task
    except asyncio.CancelledError:
        pass


# TODO: async file processing: schedule md_conversion and md_chunking
# so files are ready for analysis
@asynccontextmanager
async def lifespan(app: FastAPI):
    cerebrum_paths = CerebrumPaths()
    cerebrum_paths.init_cerebrum_dirs()

    # ─────────────────────────────────────────────────────────────
    # OFFLINE MANIFEST GENERATION — deferred, not awaited
    # ─────────────────────────────────────────────────────────────
    # This scrapes/bakes the models manifest and can be slow (network I/O).
    # Awaiting it here would block the server from accepting traffic and can
    # blow a serverless cold-boot budget (Leapcell ~10s), so we fire it as a
    # background task and let the server come up immediately.
    manifest_task = asyncio.create_task(asyncio.to_thread(_sync_manifest_worker))

    # SQL DBs necessary for file processing
    app.state.file_registry = FileRegisterInator()
    app.state.note_registry = NoteEngramRepository()
    app.state.file_chunk_registry = FileChunkRegisterInator()
    app.state.note_chunk_registry = NoteChunkRegisterInator()
    app.state.study_plan_registry = StudyPlanRegisterInator()

    # ROUTES for api level control
    app.include_router(routes_user.user_router)
    app.include_router(routes_org.org_router)
    app.include_router(routes_knowledgebase.router)
    app.include_router(routes_bubble.bubble_router)
    app.include_router(routes_chat.chat_router)
    # app.include_router(routes_projects.project_router)
    app.include_router(routes_analysis.router_analysis)
    app.include_router(routes_engrams.router_engrams)
    app.include_router(routes_study_plan.router_study_plan)
    app.include_router(routes_suggested_reading.router_suggested_reading)
    app.include_router(routes_sync.router_sync)

    # In-process background workers (file processing queue, engram generation,
    # grading drain). These run in all modes so the daemon is self-contained by
    # default. For deployments that split web and worker processes, run the
    # worker separately via `python -m features.worker` and set
    # CEREBRUM_EMBEDDED_WORKERS=0 on the web process to avoid double-processing.
    queue_task = grading_task = None
    if os.getenv("CEREBRUM_EMBEDDED_WORKERS", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    ):
        queue_task, grading_task = start_workers(
            app.state.note_registry, start_file_queue=True
        )
    yield

    manifest_task.cancel()
    if queue_task:
        queue_task.cancel()
    if grading_task:
        grading_task.cancel()
        await _await_cancelled(grading_task)


def create_api_server():
    """
    Initializes server config and middleware.
    """

    # %%
    app = FastAPI(lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def log_validation_error(request: Request, exc: RequestValidationError):
        try:
            body = await request.body()
            body_text = body.decode("utf-8", errors="replace")
        except Exception:
            body_text = "<unreadable>"
        # Keep logs bounded; validation failures can include large/ink payloads.
        if len(body_text) > 4000:
            body_text = body_text[:4000] + "...<truncated>"
        logging.getLogger("cerebrum").warning(
            "422 validation error on %s %s: %s | body=%s",
            request.method,
            request.url.path,
            exc.errors(),
            body_text,
        )
        return JSONResponse(status_code=422, content={"detail": exc.errors()})

    # Order matters: middleware added LAST runs OUTERMOST. CORS is added after
    # DaemonAuth so it wraps it — that way browser preflight (OPTIONS) is
    # answered by CORS before the key check, and the 401 from a bad/missing
    # key still carries CORS headers instead of tripping a Flutter-web client.
    app.add_middleware(DaemonAuthMiddleware)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Expose the auth headers to Swagger so its "Authorize" button can inject
    # them — the DaemonAuthMiddleware validates X-Daemon-Key (local) / bearer
    # (cloud) before any route runs, but /docs won't send those headers unless
    # they're declared as security schemes here. `X-Daemon-Key` is applied
    # globally so every "Try it out" carries it; Bearer is offered too (for
    # routes that resolve a user).
    def _custom_openapi():
        if app.openapi_schema:
            return app.openapi_schema
        from fastapi.openapi.utils import get_openapi

        schema = get_openapi(
            title="Cerebrum API",
            version="1.0.0",
            routes=app.routes,
        )
        schema.setdefault("components", {}).setdefault("securitySchemes", {}).update(
            {
                "DaemonKey": {
                    "type": "apiKey",
                    "in": "header",
                    "name": "X-Daemon-Key",
                    "description": (
                        "Local-mode transport key — the contents of "
                        "<config>/daemon_api_key.txt (printed on daemon startup)."
                    ),
                },
                "BearerAuth": {
                    "type": "http",
                    "scheme": "bearer",
                    "description": "User bearer token (cloud mode / user identity).",
                },
            }
        )
        schema["security"] = [{"DaemonKey": []}]
        app.openapi_schema = schema
        return schema

    app.openapi = _custom_openapi

    @app.get("/")
    def root():
        return {"message": "Cerebrum API is running"}

    # include routers
    # app.include_router(chat.router)
    return app


app = create_api_server()

if __name__ == "__main__":
    # Important so uvicorn doesn't run on import
    key = get_or_create_daemon_key()
    host = os.getenv("CEREBRUM_HOST", DEFAULT_HOST)
    port = int(os.getenv("CEREBRUM_PORT", str(DEFAULT_PORT)))
    print(f"\n{'='*60}\nDaemon key (enter this in the app once): {key}\n{'='*60}\n")
    uvicorn.run(app, host=host, port=port)
