"""Canonical ollama_compat feature checks."""

from features.ollama_compat.invoker_inator import ollama_chat_text
from features.ollama_compat.ollama_parser_inator import OllamaManifestGenerator


def test_ollama_compat_canonical_owners():
    assert ollama_chat_text.__module__ == "features.ollama_compat.invoker_inator"
    assert OllamaManifestGenerator.__module__ == "features.ollama_compat.ollama_parser_inator"
