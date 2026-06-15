import os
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

# Spring Boot Render URL
SPRING_API_URL = os.getenv(
    "SPRING_API",
    "https://sim-springboot.onrender.com"
)

@asynccontextmanager
async def lifespan(app: FastAPI):

    try:
        app.mongodb_client = motor.motor_asyncio.AsyncIOMotorClient(
            MONGO_URI,
            serverSelectionTimeoutMS=5000
        )

        app.mongodb = app.mongodb_client[MONGO_DB]

        print(f"[OK] FastAPI connected to MongoDB: {MONGO_DB}")

    except Exception as e:
        print(f"[ERROR] MongoDB connection failed: {e}")

    yield

    try:
        app.mongodb_client.close()
        print("[CLOSED] MongoDB connection closed")
    except Exception:
        pass


app = FastAPI(
    title="SIM FastAPI - Semantic Search Service",
    description="AI-powered semantic search for Student Information Management System",
    version="1.0.0",
    lifespan=lifespan
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(
    health.router,
    prefix="/api",
    tags=["Health"]
)

app.include_router(
    search.router,
    prefix="/api/search",
    tags=["Semantic Search"]
)

app.include_router(
    embeddings.router,
    prefix="/api/embeddings",
    tags=["Embeddings"]
)

# Root endpoint
@app.get("/")
async def root():
    return {
        "service": "SIM FastAPI Semantic Search Service",
        "status": "running"
    }


# Proxy requests to Spring Boot
@app.api_route(
    "/{path_name:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"]
)
async def mediate_to_spring(
    path_name: str,
    request: Request
):

    target_url = f"{SPRING_API_URL}/{path_name}"

    headers = dict(request.headers)
    headers.pop("host", None)

    body = await request.body()
    query_params = dict(request.query_params)

    try:
        async with httpx.AsyncClient() as client:

            response = await client.request(
                method=request.method,
                url=target_url,
                headers=headers,
                params=query_params,
                content=body,
                timeout=30.0
            )

            response_headers = {}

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

                response_headers[k] = v

            return Response(
                content=response.content,
                status_code=response.status_code,
                headers=response_headers
            )

    except httpx.RequestError as exc:

        raise HTTPException(
            status_code=503,
            detail=f"Cannot connect to Spring Boot service: {str(exc)}"
        )