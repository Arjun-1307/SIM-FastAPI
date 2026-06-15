import os
import httpx
import numpy as np
from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from sentence_transformers import SentenceTransformer

router = APIRouter()
SPRING_API = os.getenv("SPRING_API", "http://localhost:8081")

_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def build_text_for_student(record: dict) -> str:
    """Create a descriptive text snippet for embedding from a marks record."""
    return (
        f"Student {record.get('studentName', '')} "
        f"roll {record.get('rollNumber', '')} "
        f"from {record.get('department', 'unknown')} department "
        f"scored {record.get('totalMarks', 0)} total marks "
        f"({record.get('internalMarks', 0)} internal + {record.get('externalMarks', 0)} external) "
        f"in {record.get('courseName', 'unknown')} "
        f"and received grade {record.get('grade', 'N/A')} "
        f"in semester {record.get('semester', 'N/A')}."
    )


class SyncRequest(BaseModel):
    records: List[dict]


# ── Sync embeddings from performance logs ─────────────────────────────────────
@router.post("/sync")
async def sync_embeddings(body: SyncRequest, request: Request):
    """
    Accepts performance log records, generates embeddings and stores in
    student_embeddings MongoDB collection.
    """
    try:
        if not body.records:
            raise HTTPException(status_code=400, detail="records list is empty")

        model = get_model()
        db    = request.app.mongodb

        docs_to_insert = []
        for rec in body.records:
            text      = build_text_for_student(rec)
            embedding = model.encode(text).tolist()
            docs_to_insert.append({
                **rec,
                "text":      text,
                "embedding": embedding,
            })

        # Delete old embeddings for these students+courses before re-inserting
        student_course_pairs = [
            {"studentId": r["studentId"], "courseId": r.get("courseId")}
            for r in body.records
            if "studentId" in r
        ]
        if student_course_pairs:
            await db["student_embeddings"].delete_many(
                {"$or": student_course_pairs}
            )

        result = await db["student_embeddings"].insert_many(docs_to_insert)
        return {
            "success": True,
            "inserted": len(result.inserted_ids),
            "message": f"Embeddings synced for {len(result.inserted_ids)} records",
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Generate embedding for a single text ──────────────────────────────────────
class EmbedRequest(BaseModel):
    text: str

@router.post("/generate")
async def generate_embedding(body: EmbedRequest):
    """Generate a raw embedding vector for any text."""
    try:
        model     = get_model()
        embedding = model.encode(body.text).tolist()
        return {"success": True, "text": body.text, "dimensions": len(embedding), "embedding": embedding}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Count stored embeddings ────────────────────────────────────────────────────
@router.get("/count")
async def count_embeddings(request: Request):
    try:
        db    = request.app.mongodb
        count = await db["student_embeddings"].count_documents({})
        return {"success": True, "count": count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Clear all embeddings ───────────────────────────────────────────────────────
@router.delete("/clear")
async def clear_embeddings(request: Request):
    try:
        db     = request.app.mongodb
        result = await db["student_embeddings"].delete_many({})
        return {"success": True, "deleted": result.deleted_count}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
