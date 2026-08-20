import logging
from typing import List, Dict, Any, Optional, Union
from uuid import uuid4
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest_models
from app.config import settings

logger = logging.getLogger("uvicorn")


class QdrantService:
    """Qdrant Vector Engine interface layer with connection lifecycle management."""

    def __init__(self):
        self.client: Optional[QdrantClient] = None

    def connect(self):
        """Initialize Qdrant client connection."""
        try:
            logger.info(f"Connecting to Qdrant at {settings.QDRANT_HOST}:{settings.QDRANT_PORT}...")
            self.client = QdrantClient(
                host=settings.QDRANT_HOST,
                port=settings.QDRANT_PORT,
                grpc_port=settings.QDRANT_GRPC_PORT,
                api_key=settings.QDRANT_API_KEY,
                prefer_grpc=settings.QDRANT_PREFER_GRPC,
                timeout=20.0
            )
            collections = self.client.get_collections()
            logger.info(f"Connected to Qdrant successfully. Found {len(collections.collections)} collections.")
            
            self.ensure_collection(
                collection_name=settings.QDRANT_DEFAULT_COLLECTION,
                vector_size=settings.EMBEDDING_DIMENSION
            )
        except Exception as e:
            logger.error(f"Failed to connect to Qdrant: {str(e)}")

    def is_connected(self) -> bool:
        """Check if Qdrant instance is reachable."""
        try:
            if not self.client:
                return False
            self.client.get_collections()
            return True
        except Exception:
            return False

    def ensure_collection(
        self,
        collection_name: str,
        vector_size: Optional[int] = None,
        distance: str = "Cosine",
        on_disk_payload: bool = True
    ) -> bool:
        """Idempotently create collection if it does not exist."""
        if not self.client:
            return False
        size = vector_size or settings.EMBEDDING_DIMENSION
        dist = getattr(rest_models.Distance, distance.upper(), rest_models.Distance.COSINE)

        collections = [c.name for c in self.client.get_collections().collections]
        if collection_name not in collections:
            logger.info(f"Creating collection '{collection_name}' (dim={size}, dist={distance})...")
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=rest_models.VectorParams(
                    size=size,
                    distance=dist,
                    on_disk=True
                ),
                on_disk_payload=on_disk_payload
            )
            return True
        return False

    def upsert_points(
        self,
        collection_name: str,
        vectors: List[List[float]],
        payloads: List[Dict[str, Any]],
        ids: Optional[List[Union[str, int]]] = None
    ) -> List[Union[str, int]]:
        """Upsert points into Qdrant collection."""
        points = []
        point_ids = ids or [str(uuid4()) for _ in vectors]

        for pid, vec, payload in zip(point_ids, vectors, payloads):
            points.append(
                rest_models.PointStruct(
                    id=pid,
                    vector=vec,
                    payload=payload
                )
            )

        self.client.upsert(
            collection_name=collection_name,
            points=points,
            wait=True
        )
        return point_ids

    def search_similar(
        self,
        collection_name: str,
        query_vector: List[float],
        limit: int = 5,
        score_threshold: Optional[float] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Search similar vectors in collection."""
        query_filter = None
        if filters:
            conditions = []
            for k, v in filters.items():
                conditions.append(
                    rest_models.FieldCondition(
                        key=k,
                        match=rest_models.MatchValue(value=v)
                    )
                )
            query_filter = rest_models.Filter(must=conditions)

        search_result = self.client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=limit,
            score_threshold=score_threshold,
            query_filter=query_filter,
            with_payload=True
        )

        results = []
        for hit in search_result:
            payload = hit.payload or {}
            text = payload.get("text") or payload.get("content") or None
            results.append({
                "id": hit.id,
                "score": round(hit.score, 4),
                "text": text,
                "metadata": payload
            })
        return results

    def delete_points(self, collection_name: str, point_ids: List[Union[str, int]]) -> bool:
        """Delete points by IDs."""
        self.client.delete(
            collection_name=collection_name,
            points_selector=rest_models.PointIdsList(points=point_ids),
            wait=True
        )
        return True

    def get_collection_stats(self, collection_name: str) -> Dict[str, Any]:
        """Retrieve collection statistics and vector count."""
        info = self.client.get_collection(collection_name=collection_name)
        return {
            "name": collection_name,
            "status": info.status,
            "points_count": info.points_count,
            "indexed_vectors_count": info.indexed_vectors_count,
            "segments_count": info.segments_count
        }


qdrant_service = QdrantService()
