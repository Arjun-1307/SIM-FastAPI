import os
import numpy as np
from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel
from typing import Optional, List
from sentence_transformers import SentenceTransformer

router = APIRouter()

# Load model once at startup (all-MiniLM is small & fast)
_model = None

def get_model():
    global _model
    if _model is None:
        print("[INFO] Loading sentence-transformers model...")
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        print("[OK] Model loaded.")
    return _model


class SearchQuery(BaseModel):
    query: str
    top_k: Optional[int] = 10


def cosine_similarity(a: list, b: list) -> float:
    a, b = np.array(a), np.array(b)
    if np.linalg.norm(a) == 0 or np.linalg.norm(b) == 0:
        return 0.0
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ── Natural Language Query ─────────────────────────────────────────────────────
@router.post("/query")
async def semantic_search(body: SearchQuery, request: Request):
    """
    Accepts a natural language query like:
      - "students weak in mathematics"
      - "top performing students in semester"
      - "students with low attendance"
    Returns ranked results from student_embeddings collection.
    """
    try:
        model = get_model()
        db    = request.app.mongodb

        query_embedding = model.encode(body.query).tolist()

        # Fetch all stored embeddings
        cursor = db["student_embeddings"].find({}, {"_id": 0})
        docs   = await cursor.to_list(length=1000)

        if not docs:
            return {
                "success": True,
                "query": body.query,
                "results": [],
                "message": "No embeddings found. Run /api/embeddings/sync first.",
            }

        # Compute cosine similarity for each doc
        scored = []
        for doc in docs:
            emb = doc.get("embedding")
            if emb:
                score = cosine_similarity(query_embedding, emb)
                scored.append({**doc, "score": round(score, 4), "embedding": None})

        # Sort by score descending, return top_k
        scored.sort(key=lambda x: x["score"], reverse=True)
        results = scored[: body.top_k]

        return {
            "success": True,
            "query": body.query,
            "total_searched": len(docs),
            "results": results,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Keyword: Weak in Subject ───────────────────────────────────────────────────
@router.get("/weak-in-subject")
async def weak_in_subject(subject: str, threshold: int = 50, request: Request = None):
    """Find students with totalMarks below threshold in a specific subject."""
    try:
        db = request.app.mongodb
        cursor = db["student_embeddings"].find(
            {
                "courseName": {"$regex": subject, "$options": "i"},
                "totalMarks": {"$lt": threshold},
            },
            {"embedding": 0, "_id": 0},
        )
        results = await cursor.to_list(length=100)
        return {"success": True, "subject": subject, "threshold": threshold, "count": len(results), "results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Keyword: Top Performers ────────────────────────────────────────────────────
@router.get("/top-performers")
async def top_performers(semester: Optional[str] = None, limit: int = 10, request: Request = None):
    """Get top performing students, optionally filtered by semester."""
    try:
        db = request.app.mongodb
        match_filter = {}
        if semester:
            match_filter["semester"] = {"$regex": semester, "$options": "i"}

        pipeline = [
            {"$match": match_filter},
            {
                "$group": {
                    "_id": {
                        "studentId": "$studentId",
                        "studentName": "$studentName",
                        "rollNumber": "$rollNumber",
                        "department": "$department",
                    },
                    "avgMarks": {"$avg": "$totalMarks"},
                    "courses": {"$addToSet": "$courseName"},
                }
            },
            {"$sort": {"avgMarks": -1}},
            {"$limit": limit},
        ]

        cursor  = db["student_embeddings"].aggregate(pipeline)
        results = await cursor.to_list(length=limit)
        # Serialize ObjectId safely
        for r in results:
            r["avgMarks"] = round(r["avgMarks"], 2)

        return {"success": True, "semester": semester, "results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Smart suggestions ──────────────────────────────────────────────────────────
@router.get("/suggestions")
async def get_suggestions():
    return {
        "suggestions": [
            "Students weak in mathematics",
            "Top performing students in semester",
            "Students with low attendance",
            "Students who failed in physics",
            "Best students in computer science department",
            "Students scoring above 80 in all subjects",
            "Students at risk of detention",
        ]
    }
