"""Pytest configuration with isolated temporary SQLite database."""

import os
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

# Configure isolated test DB before importing app modules
TEST_DB_PATH = Path(__file__).parent / "test_lumen.db"
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB_PATH}"
os.environ["RATE_LIMIT_PER_MINUTE"] = "200"

from app.database.database import Base, engine  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def setup_test_db():
    if TEST_DB_PATH.exists():
        TEST_DB_PATH.unlink()
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)
    if TEST_DB_PATH.exists():
        TEST_DB_PATH.unlink()


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c
