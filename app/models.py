from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Union


class HealthResponse(BaseModel):
    status: str = "ok"
    app: str
    version: str
    qdrant_connected: bool
    embedding_model: str


class DocumentInput(BaseModel):
    id: Optional[Union[str, int]] = Field(default=None, description="Unique document identifier (UUID or int)")
    text: Optional[str] = Field(default=None, description="Raw text content to embed")
    vector: Optional[List[float]] = Field(default=None, description="Pre-computed vector embedding")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Arbitrary JSON metadata payload")


class UpsertRequest(BaseModel):
    collection_name: Optional[str] = Field(default=None, description="Target Qdrant collection name")
    documents: List[DocumentInput] = Field(..., description="List of documents to upsert")
    batch_size: int = Field(default=64, description="Batch processing size for embeddings")


class UpsertResponse(BaseModel):
    success: bool
    collection_name: str
    inserted_count: int
    point_ids: List[Union[str, int]]


class SearchRequest(BaseModel):
    collection_name: Optional[str] = Field(default=None, description="Target Qdrant collection")
    query_text: Optional[str] = Field(default=None, description="Natural language query text")
    query_vector: Optional[List[float]] = Field(default=None, description="Direct query vector")
    limit: int = Field(default=5, ge=1, le=100, description="Number of nearest neighbors to retrieve")
    score_threshold: Optional[float] = Field(default=None, description="Minimum similarity score threshold (0.0 - 1.0)")
    filters: Optional[Dict[str, Any]] = Field(default=None, description="Key-value metadata filter conditions")


class SearchResultItem(BaseModel):
    id: Union[str, int]
    score: float
    text: Optional[str] = None
    metadata: Dict[str, Any]


class SearchResponse(BaseModel):
    collection_name: str
    total_results: int
    query: Optional[str] = None
    results: List[SearchResultItem]


class CollectionInitRequest(BaseModel):
    collection_name: str = Field(..., description="Name of the collection to create or ensure")
    vector_size: Optional[int] = Field(default=None, description="Vector dimension size")
    distance: str = Field(default="Cosine", description="Cosine | Dot | Euclid")
    on_disk_payload: bool = Field(default=True, description="Store payload on disk for lower RAM footprint")


class DeletePointsRequest(BaseModel):
    collection_name: Optional[str] = Field(default=None, description="Target collection")
    point_ids: List[Union[str, int]] = Field(..., description="Point IDs to delete")
