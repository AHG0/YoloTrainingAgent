"""Keep unit tests isolated from the configured development MySQL database."""
from __future__ import annotations

import os

os.environ["STORAGE_BACKEND"] = "json"
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
