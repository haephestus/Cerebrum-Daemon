"""User, model, and Ollama configuration DTOs."""

from pydantic import BaseModel, Field


#############################################################################
#                                                                           #
#                        USER CONFIG MODELS                                 #
#                                                                           #
#############################################################################


class User(BaseModel):
    name: str
    password: str
    selected_chat_model: str = ""
    selected_embedding_model: str = ""


class ModelConfig(BaseModel):
    chat_model: str | None = None
    embedding_model: str | None = None
    cloud_model: str | None = None


class OllamaConfig(BaseModel):
    url: str = "https://ollama.com/download"
    api_key: str = ""
    toggle_cloud: bool = False


class UserConfig(BaseModel):
    models: ModelConfig = Field(default_factory=ModelConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
