# Configuración de KEV, puertos, rutas y constantes
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RUNS_DIR = RESULTS_DIR / "runs"
CHANGELOG_FILE = RESULTS_DIR / "experiments_changelog.json"

# Motor de decisión System 1 (kev-0.8b)
KEV_URL = os.getenv("KEV_URL", "http://127.0.0.1:8009/v1/systemone")
KEV_MODEL = os.getenv("KEV_MODEL", "kev-0.8b")
KEV_TIMEOUT_SECONDS = float(os.getenv("KEV_TIMEOUT_SECONDS", "45.0"))

# Parámetros espaciales para A1b / A6 (plano XZ)
SPATIAL_CLUSTER_RADIUS_M = 7.5
MAX_BATCH_CANDIDATES = 3

# Servidor FastAPI
SERVER_HOST = os.getenv("SERVER_HOST", "127.0.0.1")
SERVER_PORT = int(os.getenv("SERVER_PORT", "8000"))

for directory in (RESULTS_DIR, RUNS_DIR):
    directory.mkdir(parents=True, exist_ok=True)