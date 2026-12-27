"""Export one Git revision, without runtime files or local test data."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "studio-m3/"
REQUIRED = {
    "app_m3.py", "run_m3.bat", "requirements.txt", "README.md",
    "studio/m3_app.py", "studio/m3_ui.py", "studio/vision.py",
    "assets/models/face_landmarker.task", "assets/models/hand_landmarker.task",
    "assets/models/selfie_segmenter.tflite", "assets/models/README.md",
    "assets/ui/home.jpg", "assets/ui/guide.png", "assets/ui/page_base.png",
    "assets/ui/back_button.png", "assets/sounds/shutter.wav",
}
OMIT = {".git", ".venv", "__pycache__", ".pytest_cache", ".idea", "output", "data"}


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, encoding="utf-8").strip()


def verify(path: Path) -> None:
    with ZipFile(path) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Corrupt file: {bad}")
        files = {
            item.filename.removeprefix(PREFIX): item
            for item in archive.infolist() if not item.is_dir()
        }
        missing = sorted(REQUIRED - files.keys())
        if missing:
            raise ValueError(f"Missing: {missing}")
        for name, item in files.items():
            if OMIT.intersection(name.split("/")) or name.endswith((".pyc", ".tmp", ".log")):
                raise ValueError(f"Unexpected file: {name}")
            if name in REQUIRED and not item.file_size:
                raise ValueError(f"Empty: {name}")
            if name.endswith((".task", ".tflite")) and item.file_size < 1024:
                raise ValueError(f"Check model binary: {name}")
        print(f"ZIP OK: {len(files)} files")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", nargs="?", type=Path, default=ROOT.parent / "release")
    args = parser.parse_args()
    if git("status", "--porcelain"):
        raise SystemExit("Review and commit project changes before packaging.")
    revision = git("rev-parse", "HEAD")
    dest = args.destination.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / f"M3-{revision[:12]}.zip"
    if target.exists():
        raise SystemExit(f"Already exists: {target}")
    # Only committed project files enter the archive, even after a camera session.
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        candidate = Path(tmp) / target.name
        git("archive", "--format=zip", f"--prefix={PREFIX}", f"--output={candidate}",
            revision, "--", "app_m*.py", "run_m*.bat", "README.md", "requirements.txt",
            "assets", "studio", "scripts", "tests", "docs")
        verify(candidate)
        candidate.rename(target)
    with target.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    target.with_suffix(".sha256").write_text(f"{digest}  {target.name}\n", encoding="ascii")
    print(f"Revision: {revision}\nFile: {target.name}\nSHA256: {digest}")


if __name__ == "__main__":
    main()
