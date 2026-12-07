


"""Application configuration for Personalized Learning OS."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
DEFAULT_DB_PATH = BASE_DIR / "learning_os.db"

if os.getenv("VERCEL") and not os.getenv("DATABASE_URL"):
    DATABASE_URL = "sqlite:////tmp/learning_os.db"
else:
    DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH.as_posix()}")

SECRET_KEY = os.getenv("LEARNING_OS_SECRET", "personalos-mvp-dev-secret-change-in-prod")
TOKEN_TTL_SECONDS = int(os.getenv("TOKEN_TTL_SECONDS", str(60 * 60 * 24 * 7)))

# Mastery thresholds defined by PRD Section 5.2
STRONG_THRESHOLD = 80.0
NEEDS_IMPROVEMENT_THRESHOLD = 40.0


