# tests/test_config.py
import os

from app.config import Settings


def test_settings_load_from_env(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("PDF_SOURCE_DIR", "/tmp/docs")
    settings = Settings(_env_file=None)
    assert settings.groq_api_key == "test-key"
    assert settings.pdf_source_dir == "/tmp/docs"
    assert settings.groq_model == "openai/gpt-oss-120b"
