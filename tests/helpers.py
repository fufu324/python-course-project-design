from __future__ import annotations

import shutil
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_ARTIFACT_ROOT = PROJECT_ROOT / "output" / "test-artifacts"


def make_test_directory() -> Path:
    TEST_ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    directory = TEST_ARTIFACT_ROOT / f"case-{uuid.uuid4().hex}"
    directory.mkdir()
    return directory


def remove_test_directory(directory: Path) -> None:
    shutil.rmtree(directory, ignore_errors=True)
