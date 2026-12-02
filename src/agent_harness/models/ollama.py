import httpx

class OllamaClient:

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
    ) -> None:
        self.model = model
        self.base_url = base_url

    def generate(self, prompt: str) -> dict:
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "stream": False,
        }

        with httpx.Client(timeout=120.0) as client:

            response = client.post(
                f"{self.base_url}/api/chat",
                json=payload,
            )

            response.raise_for_status()

            return response.json()
