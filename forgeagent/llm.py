"""Small Ollama adapter. Keeps provider-specific details outside the agent loop."""
import json
import urllib.error
import urllib.request

class LLMError(RuntimeError):
    pass

class OllamaClient:
    def __init__(self, model: str, host: str, timeout: int = 240):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def chat_json(self, messages: list[dict]) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1, "num_ctx": 8192},
        }
        req = urllib.request.Request(
            self.host + "/api/chat",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                raw = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:1500]
            raise LLMError(f"Ollama HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise LLMError(f"Cannot reach Ollama at {self.host}: {exc}") from exc
        content = raw.get("message", {}).get("content", "")
        try:
            result = json.loads(content)
        except (TypeError, json.JSONDecodeError) as exc:
            raise LLMError(f"Model returned invalid JSON: {content[:1200]}") from exc
        if not isinstance(result, dict):
            raise LLMError("Expected a JSON object from the model.")
        return result
