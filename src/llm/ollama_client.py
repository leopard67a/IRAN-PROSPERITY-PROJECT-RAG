"""
Ollama LLM client.
Communicates with the local Ollama server via HTTP API.
"""

import requests
from typing import Optional


class OllamaClient:
    """Wrapper for local Ollama LLM with health checks and error handling."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:14b-instruct",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def health_check(self) -> bool:
        """Verify Ollama server is running and reachable."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except requests.ConnectionError:
            return False
        except Exception:
            return False

    def model_available(self) -> bool:
        """Check if the configured model is pulled in Ollama."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code != 200:
                return False
            models = response.json().get("models", [])
            model_names = [m.get("name", "") for m in models]
            # Check exact match or match without tag
            base_model = self.model.split(":")[0]
            return any(
                self.model in name or base_model in name
                for name in model_names
            )
        except Exception:
            return False

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """
        Generate a response using Ollama's chat API.

        Uses the /api/chat endpoint for proper system/user role separation.

        Args:
            system_prompt: System instructions (extractive-only rules)
            user_prompt: User query with retrieved context

        Returns:
            Generated text response
        """
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }

        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=120,  # LLM generation can take a while
            )

            if response.status_code != 200:
                return f"Error: Ollama returned status {response.status_code}: {response.text}"

            result = response.json()
            return result.get("message", {}).get("content", "").strip()

        except requests.Timeout:
            return "Error: LLM request timed out. The model may be loading."
        except requests.ConnectionError:
            return "Error: Cannot connect to Ollama. Is it running? Start with: ollama serve"
        except Exception as e:
            return f"Error: {str(e)}"

    def get_status(self) -> dict:
        """Get Ollama server and model status for display."""
        server_ok = self.health_check()
        model_ok = self.model_available() if server_ok else False
        return {
            "server_running": server_ok,
            "model_available": model_ok,
            "model_name": self.model,
            "base_url": self.base_url,
        }
