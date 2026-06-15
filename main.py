import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import motor.motor_asyncio

load_dotenv()

from routes import health

MONGO_URI = os.getenv("MONGODB_URI")
MONGO_DB = os.getenv("MONGODB_DB", "studentdb")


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

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Only health router enabled
app.include_router(
    health.router,
    prefix="/api",
    tags=["Health"]
)


@app.get("/")
async def root():
    return {
        "service": "SIM FastAPI Semantic Search Service",
        "status": "running"
    }