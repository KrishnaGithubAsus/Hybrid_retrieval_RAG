"""
ollama_client.py
----------------
Lightweight REST client for communicating with the local Ollama server.
Reused for both Step 6 (Query Rewriting, Multi-Query, HyDE) and Step 7
(Grounded RAG Answer Generation).
"""

from typing import Any, Dict, List
import requests


DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2:1b"


class OllamaClient:
    """HTTP client for Ollama's /api/chat and /api/tags endpoints."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_OLLAMA_MODEL,
        timeout: int = 60,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.chat_endpoint = f"{self.base_url}/api/chat"
        self.tags_endpoint = f"{self.base_url}/api/tags"

    def is_available(self) -> bool:
        """Returns True if the local Ollama server responds cleanly."""
        try:
            resp = requests.get(self.tags_endpoint, timeout=3)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
    ) -> str:
        """Sends a non-streaming chat completion request and returns text content."""
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        response = requests.post(self.chat_endpoint, json=payload, timeout=self.timeout)
        response.raise_for_status()
        data = response.json()
        return data.get("message", {}).get("content", "").strip()
