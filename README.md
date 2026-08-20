# n8n Qdrant FastAPI Bridge ⚡

An enterprise-grade, high-throughput FastAPI bridge and middleware layer connecting **n8n automation workflows** with the **Qdrant Vector Database**. Built for production RevOps, automated RAG pipelines, and self-hosted AI agents.

[![Docker Compose](https://img.shields.io/badge/docker--compose-ready-blue.svg)](docker-compose.yml)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111.0-009688.svg)](https://fastapi.tiangolo.com)
[![Qdrant](https://img.shields.io/badge/Qdrant-v1.9.2-red.svg)](https://qdrant.tech)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> 📖 **Architecture & Benchmark Reference:** Read the in-depth technical analysis and real-world latency benchmarks at [Pinecone vs Qdrant on Vultr: High-Scale Vector Benchmark](https://whoisalfaz.me/blog/pinecone-vs-qdrant-vultr-benchmark/).

---

## 🎯 Key Capabilities

- **Zero-Latency In-Memory Embeddings:** Built-in ONNX runtime via `FastEmbed` (`BAAI/bge-small-en-v1.5`) generates 384-dimensional vector embeddings in sub-5ms without external API rate limits or recurring costs.
- **Native n8n HTTP Request Compatibility:** Standardized JSON payloads matching n8n `HTTP Request` node conventions for single and batch vector ingestion.
- **Idempotent Collection Initialization:** Auto-provisions Qdrant collections with on-disk payload indexing to minimize RAM footprint on cloud VPS (Vultr / Hetzner).
- **Hybrid & Filtered Vector Search:** Full support for payload metadata filtering (e.g., tenant ID, source URL, date range, author).
- **Production-Ready Docker Stack:** Complete `docker-compose.yml` with healthchecks, isolated bridge network, and persistent storage.

---

## 🏗️ Architecture Overview

```mermaid
graph LR
    A[n8n Workflow] -->|POST /api/v1/documents/upsert| B[FastAPI Bridge]
    A -->|POST /api/v1/documents/search| B
    B -->|FastEmbed ONNX| C[Dense Vector]
    B -->|REST / gRPC| D[(Qdrant Vector DB)]
```

---

## 🚀 Quick Start

### 1. Clone & Configure Environment

```bash
git clone https://github.com/AlfazMahmudRizve/n8n-qdrant-fastapi-bridge.git
cd n8n-qdrant-fastapi-bridge
cp .env.example .env
```

### 2. Launch with Docker Compose

```bash
docker compose up -d --build
```

### 3. Verify Health

```bash
curl http://localhost:8000/health
```

Response:
```json
{
  "status": "healthy",
  "app": "n8n-qdrant-fastapi-bridge",
  "version": "1.0.0",
  "qdrant_connected": true,
  "embedding_model": "BAAI/bge-small-en-v1.5"
}
```

Interactive Swagger UI is available at `http://localhost:8000/docs`.

---

## 📡 API Endpoints

### 1. Ingest & Upsert Documents (`POST /api/v1/documents/upsert`)

```bash
curl -X POST http://localhost:8000/api/v1/documents/upsert \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer secret_bridge_token" \
  -d '{
    "collection_name": "knowledge_base",
    "documents": [
      {
        "text": "Qdrant delivers sub-5ms semantic search with lower memory usage than Pinecone.",
        "metadata": {
          "source": "benchmark_report",
          "author": "Alfaz Mahmud Rizve",
          "url": "https://whoisalfaz.me/blog/pinecone-vs-qdrant-vultr-benchmark/"
        }
      }
    ]
  }'
```

### 2. Semantic Search (`POST /api/v1/documents/search`)

```bash
curl -X POST http://localhost:8000/api/v1/documents/search \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer secret_bridge_token" \
  -d '{
    "collection_name": "knowledge_base",
    "query_text": "Which vector database is best for self-hosting on Vultr?",
    "limit": 3,
    "score_threshold": 0.70
  }'
```

---

## 🧩 n8n Integration Guide

1. In n8n, create an **HTTP Request** node.
2. Set Method to `POST`.
3. Set URL to `http://fastapi-bridge:8000/api/v1/documents/upsert` (if inside same docker network) or your public domain.
4. Set Authentication to **Header Auth**: `Authorization: Bearer <API_BEARER_TOKEN>`.
5. Map document body JSON with your CRM, support ticket, or blog post content.

---

## 📊 Performance & Scaling

For benchmarks comparing self-hosted Qdrant on Vultr Cloud Compute vs Pinecone Serverless across 1M+ vectors, throughput (QPS), and 99th-percentile latency, visit [whoisalfaz.me/blog/pinecone-vs-qdrant-vultr-benchmark](https://whoisalfaz.me/blog/pinecone-vs-qdrant-vultr-benchmark/).

---

## 📄 License

MIT © [Alfaz Mahmud Rizve](https://whoisalfaz.me)
