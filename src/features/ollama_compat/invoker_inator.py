import json
import logging
from typing import Any

import requests
from ollama import Client

from features.user.service.config import ConfigManager, should_use_cloud
from features.user.models.config import UserConfig

OLLAMA_CLOUD = "https://ollama.com"


def _api_key() -> str:
    """Resolve the API key fresh on every call.

    The old code computed this (and `is_local`) at import time, so a
    config change mid-session silently kept using the old key. Read it
    per call so whatever was saved last wins.
    """
    return str(ConfigManager().load_config().ollama.api_key or "")


def _output_schema(schema: dict) -> dict:
    """Extract the real JSON Schema from an app-level schema dict.

    The wrapped schemas (constants.py, ai_grading.py) carry
    schema_id/system/input/max_tokens keys that are NOT JSON Schema
    keywords. Ollama's `format=` must be a plain JSON Schema — passing
    the wrapper breaks structured-output enforcement and the model
    answers with prose instead of JSON. Schemas that are already plain
    JSON Schema (e.g. CHUNK_ANALYSIS_SCHEMA, STUDY_PLAN_SCHEMA) have no
    "output" key and pass through unchanged.
    """
    if isinstance(schema, dict) and isinstance(schema.get("output"), dict):
        return schema["output"]
    return schema


def _system_prompt(schema: dict) -> str:
    """Pull the system persona out of the schema wrapper.

    The wrapped schemas define a `system` prompt, but no caller ever
    passed it to the model — the grader called the model with only a
    user message, so the "You are an academic examiner" instruction was
    silently dropped before the first token was generated.
    """
    if isinstance(schema, dict):
        return str(schema.get("system", "") or "")
    return ""


def _strip_code_fence(text: str) -> str | None:
    """Strip a ```json ... ``` fence around a model response, if present.

    Most common deviation from strict JSON when format=enforcement is
    unavailable: the model wraps its answer in a markdown code block.
    Returns the fenced body, or None when there is no matching fence.
    """
    stripped = text.strip()
    if not (stripped.startswith("```") and stripped.endswith("```")):
        return None
    body = stripped[3:-3].strip()
    if body.lower().startswith("json"):
        body = body[4:].strip()
    return body or None


def _parse_model_json(response_text: str) -> dict[str, Any]:
    """Parse a model response as a JSON object.

    Tries the raw text first (format=schema should already enforce it),
    then retries with a markdown code fence stripped. On failure the
    offending text is logged and surfaced in the exception — a real
    format failure must be diagnosable, not a blind "invalid JSON".
    """
    try:
        return json.loads(response_text)
    except json.JSONDecodeError as e:
        fenced = _strip_code_fence(response_text)
        if fenced is not None:
            try:
                return json.loads(fenced)
            except json.JSONDecodeError:
                pass
        snippet = response_text[:1000]
        logging.error("[OLLAMA] non-JSON model response: %r", snippet)
        raise ValueError(
            f"Model returned invalid JSON (first 1000 chars): {snippet!r}"
        ) from e


def ollama_local_call(prompt: str, analyses_schema: dict) -> str:
    config = ConfigManager().load_config()
    base_url = getattr(config.models, "ollama_base_url", "http://127.0.0.1:11434")

    payload = {
        "model": config.models.chat_model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_ctx": 8192},
        "format": _output_schema(analyses_schema),
    }

    resp = requests.post(f"{base_url}/api/generate", json=payload, timeout=600)
    resp.raise_for_status()

    raw = resp.json()
    logging.info(f"[OLLAMA] response keys: {list(raw.keys())}")

    response_text = raw.get("response")

    if not response_text:
        logging.error(
            f"[OLLAMA] empty/null response field. Full payload: {json.dumps(raw)[:1000]}"
        )
        raise ValueError(
            f"Ollama returned no response content. Keys: {list(raw.keys())}"
        )

    logging.info(f"[OLLAMA] response received — {len(response_text)} chars")
    return response_text


def ollama_local_call2(
    prompt: str, schema: dict, system_prompt: str = ""
) -> dict[str, Any]:
    config = ConfigManager().load_config()
    base_url = getattr(config.models, "ollama_base_url", "http://127.0.0.1:11434")

    # If the caller didn't pass an explicit system prompt, honor the one
    # defined on the schema wrapper (constants.py / ai_grading.py).
    system_prompt = system_prompt or _system_prompt(schema)

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": config.models.chat_model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0, "num_ctx": 8192},
        "format": _output_schema(schema),
    }

    resp = requests.post(f"{base_url}/api/chat", json=payload, timeout=600)
    resp.raise_for_status()
    raw = resp.json()

    logging.info(f"[OLLAMA] response keys: {list(raw.keys())}")
    logging.info(f"[OLLAMA] done_reason: {raw.get('done_reason')}")

    response_text = raw.get("message", {}).get("content")

    if not response_text:
        logging.error(
            f"[OLLAMA] empty/null response field. Full payload: {json.dumps(raw)[:1000]}"
        )
        raise ValueError(
            f"Ollama returned no response content. Keys: {list(raw.keys())}, "
            f"done_reason: {raw.get('done_reason')}"
        )

    logging.info(f"[OLLAMA] response received — {len(response_text)} chars")
    return _parse_model_json(response_text)


def ollama_cloud_call(
    prompt: str,
    schema: dict[str, Any],
) -> dict[str, Any]:
    config = ConfigManager().load_config()
    model = str(getattr(config.models, "cloud_chat_model", config.models.cloud_model))

    client = Client(
        host=OLLAMA_CLOUD,
        headers={"Authorization": f"Bearer {_api_key()}"},
    )

    # client.generate() only accepts a raw prompt string — it cannot carry a
    # system message. Use chat() so the schema's system persona is actually
    # sent (previously it was dropped on the floor for cloud calls).
    messages = []
    system = _system_prompt(schema)
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = client.chat(
        model=model,
        messages=messages,
        format=_output_schema(schema),
        options={"temperature": 0},
    )

    # response.message is a Message dataclass in ollama-python (attribute
    # access); some proxies/fixtures return a plain dict instead. Accept
    # either so the cloud path can't blow up on attribute-vs-key access.
    message = response.message or {}
    response_text = (
        message.get("content", "")
        if isinstance(message, dict)
        else getattr(message, "content", "") or ""
    )

    if not response_text:
        raise ValueError("Ollama cloud returned no response content.")

    return _parse_model_json(response_text)


def ollama_chat_text(
    prompt: str,
    system_prompt: str = "",
    config: UserConfig | None = None,
    *,
    temperature: float = 0.2,
    history: list[dict[str, str]] | None = None,
) -> str:
    """Free-text chat completion (local or cloud).

    The other invokers in this module pass `format=` because their callers
    want structured JSON. Chat answers are prose; forcing a schema here would
    make Ollama return an empty/JSON blob instead of an answer, so this path
    deliberately sends no `format`.

    `history` is prior turns in chronological order (`role`/`content`). It is
    inserted between the system prompt and the current user prompt so callers
    that persist chat can opt into multi-turn answers without duplicating the
    message-assembly logic.
    """
    cfg = config or ConfigManager().load_config()

    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    for turn in history or []:
        role = turn.get("role")
        content = turn.get("content")
        if role in {"system", "user", "assistant"} and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": prompt})

    if should_use_cloud(cfg):
        model = str(
            getattr(cfg.models, "cloud_chat_model", cfg.models.cloud_model)
        )
        client = Client(
            host=OLLAMA_CLOUD,
            headers={"Authorization": f"Bearer {_api_key()}"},
        )
        response = client.chat(
            model=model,
            messages=messages,
            options={"temperature": temperature},
        )
        message = response.message or {}
        response_text = (
            message.get("content", "")
            if isinstance(message, dict)
            else getattr(message, "content", "") or ""
        )
    else:
        base_url = getattr(
            cfg.models, "ollama_base_url", "http://127.0.0.1:11434"
        )
        payload = {
            "model": cfg.models.chat_model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": 8192},
        }
        resp = requests.post(f"{base_url}/api/chat", json=payload, timeout=600)
        resp.raise_for_status()
        response_text = (resp.json().get("message") or {}).get("content", "")

    if not response_text:
        raise ValueError("Ollama returned no chat response content.")

    return response_text.strip()
