from fastapi import APIRouter

router = APIRouter()

@router.get("/health")
async def health_check():
    return {
        "service": "SIM FastAPI Semantic Search",
        "status": "running",
        "port": 5002,
        "endpoints": [
            "GET  /api/health",
            "POST /api/search/query",
            "GET  /api/search/weak-in-subject",
            "GET  /api/search/top-performers",
            "POST /api/embeddings/generate",
            "POST /api/embeddings/sync",
        ],
    }
