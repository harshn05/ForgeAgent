from dataclasses import dataclass
import os

@dataclass(frozen=True)
class Config:
    model: str = os.getenv("FORGEAGENT_MODEL", "qwen2.5-coder:7b")
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    request_timeout: int = int(os.getenv("FORGEAGENT_TIMEOUT", "240"))
    max_steps: int = int(os.getenv("FORGEAGENT_MAX_STEPS", "24"))
    max_context_chars: int = int(os.getenv("FORGEAGENT_CONTEXT_CHARS", "24000"))
