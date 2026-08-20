import logging
from typing import List, Optional
from app.config import settings

logger = logging.getLogger("uvicorn")

try:
    from fastembed import TextEmbedding
    _fastembed_available = True
except ImportError:
    _fastembed_available = False
    TextEmbedding = None


class EmbeddingService:
    """Handles text-to-vector embedding generation."""

    def __init__(self):
        self.provider = settings.EMBEDDING_PROVIDER.lower()
        self.model_name = settings.EMBEDDING_MODEL
        self._fastembed_model = None

        if self.provider == "fastembed":
            if _fastembed_available:
                logger.info(f"Loading FastEmbed model: {self.model_name}...")
                self._fastembed_model = TextEmbedding(model_name=self.model_name)
                logger.info("FastEmbed model loaded successfully.")
            else:
                logger.warning("FastEmbed package not installed. Falling back to passthrough vector mode.")

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for a list of string chunks."""
        if not texts:
            return []

        if self.provider == "fastembed" and self._fastembed_model:
            embeddings = list(self._fastembed_model.embed(texts))
            return [emb.tolist() for emb in embeddings]

        elif self.provider == "openai":
            import httpx
            if not settings.OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY is not configured.")
            
            with httpx.Client(timeout=30.0) as client:
                res = client.post(
                    "https://api.openai.com/v1/embeddings",
                    headers={"Authorization": f"Bearer {settings.OPENAI_API_KEY}"},
                    json={"input": texts, "model": self.model_name}
                )
                res.raise_for_status()
                data = res.json()
                return [item["embedding"] for item in data["data"]]

        else:
            raise ValueError(
                f"Embedding provider '{self.provider}' requires pre-computed 'vector' in document payloads."
            )

    def embed_single(self, text: str) -> List[float]:
        """Generate embedding for a single text query."""
        results = self.embed_texts([text])
        if not results:
            raise ValueError("Failed to generate embedding for query.")
        return results[0]


embedding_service = EmbeddingService()
