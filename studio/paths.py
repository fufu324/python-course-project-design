from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "assets"
MODELS_DIR = ASSETS_DIR / "models"
BACKGROUNDS_DIR = ASSETS_DIR / "backgrounds"
ACCESSORIES_DIR = ASSETS_DIR / "accessories"
SOUNDS_DIR = ASSETS_DIR / "sounds"
COLLAGE_TEMPLATES_DIR = ASSETS_DIR / "collage_templates"
FRAMES_DIR = ASSETS_DIR / "frames"
UI_ASSETS_DIR = ASSETS_DIR / "ui"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
PHOTOS_DIR = OUTPUT_DIR / "photos"
COLLAGES_DIR = OUTPUT_DIR / "collages"
M2_REPORT_PATH = OUTPUT_DIR / "m2_report.json"
SETTINGS_PATH = DATA_DIR / "settings.json"

FACE_MODEL_PATH = MODELS_DIR / "face_landmarker.task"
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
SEGMENTER_MODEL_PATH = MODELS_DIR / "selfie_segmenter.tflite"
DEMO_BACKGROUND_PATH = BACKGROUNDS_DIR / "studio_room.png"
DEMO_GLASSES_PATH = ACCESSORIES_DIR / "round_glasses.png"
SHUTTER_SOUND_PATH = SOUNDS_DIR / "shutter.wav"


def ensure_output_dir() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR
