import os
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, Response, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import httpx
import motor.motor_asyncio

load_dotenv()

from routes import search, embeddings, health

MONGO_URI = os.getenv("MONGODB_URI")
MONGO_DB = os.getenv("MONGODB_DB", "studentdb")

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.mongodb_client = motor.motor_asyncio.AsyncIOMotorClient(MONGO_URI)
    app.mongodb = app.mongodb_client[MONGO_DB]
    print(f"✅ FastAPI connected to MongoDB: {MONGO_DB}")

    yield

    app.mongodb_client.close()
    print("🔒 MongoDB connection closed")

app = FastAPI(
    title="SIM FastAPI - Semantic Search Service",
    description="AI-powered semantic search for Student Information Management System",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api", tags=["Health"])
app.include_router(search.router, prefix="/api/search", tags=["Semantic Search"])
app.include_router(embeddings.router, prefix="/api/embeddings", tags=["Embeddings"])

@app.get("/")
async def root():
    return {
        "service": "SIM FastAPI Semantic Search Service",
        "status": "running"
    }

# Spring Boot Render URL
SPRING_API_URL = os.getenv(
    "SPRING_API",
    "https://sim-springboot.onrender.com"
)

@app.api_route(
    "/{path_name:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"]
)
async def mediate_to_spring(path_name: str, request: Request):

    target_url = f"{SPRING_API_URL}/{path_name}"

    headers = dict(request.headers)
    headers.pop("host", None)

    body = await request.body()
    query_params = dict(request.query_params)

    async with httpx.AsyncClient() as client:
        try:
            response = await client.request(
                method=request.method,
                url=target_url,
                headers=headers,
                params=query_params,
                content=body,
                timeout=30.0
            )

            res_headers = {}

            for k, v in response.headers.items():
                if k.lower() in [
                    "content-encoding",
                    "content-length",
                    "transfer-encoding",
                    "connection",
                    "access-control-allow-origin",
                    "access-control-allow-credentials",
                    "access-control-allow-methods",
                    "access-control-allow-headers",
                    "access-control-expose-headers"
                ]:
                    continue

                res_headers[k] = v

            return Response(
                content=response.content,
                status_code=response.status_code,
                headers=res_headers
            )

        except httpx.RequestError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Cannot connect to Spring Boot service: {str(exc)}"
            )

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", 8000))
    )