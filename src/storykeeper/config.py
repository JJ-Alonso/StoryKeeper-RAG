
from pathlib import Path
import os

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
CHAPTERS_DIR = DATA_DIR / "demo" / "chapters"

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
GENERATION_MODEL = os.getenv("GENERATION_MODEL", "gemma3:4b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")

QDRANT_PATH = ROOT_DIR / os.getenv("QDRANT_PATH", "data/qdrant")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "4"))


# Auxiliary machine learning classifier.
ML_ENABLED = os.getenv(
    "ML_ENABLED", "true"
).strip().lower() in {"1", "true", "yes", "on"}

ML_MODEL_PATH = ROOT_DIR / os.getenv(
    "ML_MODEL_PATH",
    "data/ml/artifacts/models/logistic_regression.joblib",
)

ML_METADATA_PATH = ROOT_DIR / os.getenv(
    "ML_METADATA_PATH",
    "data/ml/artifacts/reports/model_selection.json",
)
