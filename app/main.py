import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Security, Depends, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, Any
from uuid import uuid4

from app.config import settings
from app.models import (
    HealthResponse,
    UpsertRequest,
    UpsertResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
    CollectionInitRequest,
    DeletePointsRequest
)
from app.services.qdrant_service import qdrant_service
from app.services.embedding_service import embedding_service

logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("n8n-bridge")

security = HTTPBearer(auto_error=False)


def verify_token(credentials: HTTPAuthorizationCredentials = Security(security)):
    """Optional Bearer Token authorization check for n8n webhooks."""
    if settings.API_BEARER_TOKEN:
        if not credentials or credentials.credentials != settings.API_BEARER_TOKEN:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing Bearer Authentication Token"
            )
    return True


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events."""
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}...")
    qdrant_service.connect()
    yield
    logger.info("Shutting down n8n-qdrant-fastapi-bridge.")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="High-performance FastAPI bridge connecting n8n automation workflows to Qdrant vector database.",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["General"])
async def root():
    return {
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "status": "running",
        "reference": "https://whoisalfaz.me/blog/pinecone-vs-qdrant-vultr-benchmark/"
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    connected = qdrant_service.is_connected()
    return HealthResponse(
        status="healthy" if connected else "degraded",
        app=settings.APP_NAME,
        version=settings.APP_VERSION,
        qdrant_connected=connected,
        embedding_model=settings.EMBEDDING_MODEL
    )


@app.post("/api/v1/collections/ensure", dependencies=[Depends(verify_token)], tags=["Collections"])
async def ensure_collection(payload: CollectionInitRequest):
    """Ensure a collection exists with target vector dimension and metric."""
    try:
        created = qdrant_service.ensure_collection(
            collection_name=payload.collection_name,
            vector_size=payload.vector_size,
            distance=payload.distance,
            on_disk_payload=payload.on_disk_payload
        )
        return {
            "success": True,
            "collection_name": payload.collection_name,
            "action": "created" if created else "already_exists"
        }
    except Exception as e:
        logger.error(f"Error ensuring collection: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/collections/{collection_name}/stats", dependencies=[Depends(verify_token)], tags=["Collections"])
async def get_collection_stats(collection_name: str):
    """Retrieve point count and index status for a collection."""
    try:
        return qdrant_service.get_collection_stats(collection_name)
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Collection not found: {str(e)}")


@app.post("/api/v1/documents/upsert", response_model=UpsertResponse, dependencies=[Depends(verify_token)], tags=["Vectors"])
async def upsert_documents(request: UpsertRequest):
    """
    Ingest and upsert documents from n8n HTTP Request node.
    Automatically generates dense embeddings if text is provided without vector.
    """
    try:
        target_collection = request.collection_name or settings.QDRANT_DEFAULT_COLLECTION
        texts_to_embed = []
        embed_indices = []
        vectors = []
        payloads = []
        ids = []

        for idx, doc in enumerate(request.documents):
            doc_id = str(doc.id) if doc.id is not None else str(uuid4())
            ids.append(doc_id)

            payload = dict(doc.metadata)
            if doc.text:
                payload["text"] = doc.text
            payloads.append(payload)

            if doc.vector:
                vectors.append(doc.vector)
            elif doc.text:
                texts_to_embed.append(doc.text)
                embed_indices.append(idx)
                vectors.append(None)
            else:
                raise HTTPException(
                    status_code=400,
                    detail=f"Document at index {idx} must provide either text or vector."
                )

        if texts_to_embed:
            generated_embeddings = embedding_service.embed_texts(texts_to_embed)
            for emb_idx, emb in zip(embed_indices, generated_embeddings):
                vectors[emb_idx] = emb

        inserted_ids = qdrant_service.upsert_points(
            collection_name=target_collection,
            vectors=vectors,
            payloads=payloads,
            ids=ids
        )

        return UpsertResponse(
            success=True,
            collection_name=target_collection,
            inserted_count=len(inserted_ids),
            point_ids=inserted_ids
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upsert failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Upsert operation failed: {str(e)}")


@app.post("/api/v1/documents/search", response_model=SearchResponse, dependencies=[Depends(verify_token)], tags=["Vectors"])
async def search_documents(request: SearchRequest):
    """
    Semantic vector search for n8n RAG and AI Agent tool calls.
    Takes natural query_text or precomputed query_vector.
    """
    try:
        target_collection = request.collection_name or settings.QDRANT_DEFAULT_COLLECTION

        if request.query_vector:
            query_vec = request.query_vector
        elif request.query_text:
            query_vec = embedding_service.embed_single(request.query_text)
        else:
            raise HTTPException(
                status_code=400,
                detail="Search request must provide either query_text or query_vector."
            )

        results = qdrant_service.search_similar(
            collection_name=target_collection,
            query_vector=query_vec,
            limit=request.limit,
            score_threshold=request.score_threshold,
            filters=request.filters
        )

        formatted_items = [SearchResultItem(**item) for item in results]

        return SearchResponse(
            collection_name=target_collection,
            total_results=len(formatted_items),
            query=request.query_text,
            results=formatted_items
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Search failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Search operation failed: {str(e)}")


@app.post("/api/v1/documents/delete", dependencies=[Depends(verify_token)], tags=["Vectors"])
async def delete_documents(request: DeletePointsRequest):
    """Delete points from collection by ID list."""
    try:
        target_collection = request.collection_name or settings.QDRANT_DEFAULT_COLLECTION
        qdrant_service.delete_points(target_collection, request.point_ids)
        return {
            "success": True,
            "collection_name": target_collection,
            "deleted_count": len(request.point_ids)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
