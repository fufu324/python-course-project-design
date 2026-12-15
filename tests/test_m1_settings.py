from __future__ import annotations

import json
import unittest
from dataclasses import replace

from studio.catalog import ACCESSORY_IDS, BACKGROUND_IDS
from studio.settings import AppSettings, SettingsStore, normalize_settings
from tests.helpers import make_test_directory, remove_test_directory


class SettingsTests(unittest.TestCase):
    def test_missing_file_uses_defaults_without_writing(self) -> None:
        directory = make_test_directory()
        try:
            path = directory / "nested" / "settings.json"
            result = SettingsStore(path).load()
            self.assertEqual(result.settings, AppSettings())
            self.assertIsNone(result.warning)
            self.assertFalse(path.exists())
        finally:
            remove_test_directory(directory)

    def test_save_and_load_round_trip_all_selections(self) -> None:
        directory = make_test_directory()
        try:
            path = directory / "settings.json"
            store = SettingsStore(path)
            expected = AppSettings(
                background_mode="blur",
                background_id=BACKGROUND_IDS[1],
                glasses_enabled=False,
                accessory_id=ACCESSORY_IDS[2],
                glasses_mode="multi",
            )
            self.assertEqual(store.save(expected), expected)
            self.assertEqual(store.load().settings, expected)
            self.assertEqual([item.name for item in directory.iterdir()], ["settings.json"])
        finally:
            remove_test_directory(directory)

    def test_corrupt_json_falls_back_to_defaults_with_warning(self) -> None:
        directory = make_test_directory()
        try:
            path = directory / "settings.json"
            path.write_text("{broken", encoding="utf-8")
            result = SettingsStore(path).load()
            self.assertEqual(result.settings, AppSettings())
            self.assertIsNotNone(result.warning)
            self.assertIn("默认设置", result.warning or "")
        finally:
            remove_test_directory(directory)

    def test_invalid_fields_are_repaired_and_reported(self) -> None:
        candidate = {
            "background_mode": "magic",
            "background_id": "removed-background",
            "glasses_enabled": "yes",
            "accessory_id": "removed-accessory",
            "glasses_mode": "crowd",
        }
        settings, issues = normalize_settings(candidate)
        self.assertEqual(settings, AppSettings())
        self.assertEqual(
            set(issues),
            {"背景模式", "背景素材", "眼镜开关", "眼镜素材", "人物模式"},
        )

    def test_valid_false_switch_and_non_default_choices_are_preserved(self) -> None:
        candidate = {
            "background_mode": "blur",
            "background_id": BACKGROUND_IDS[-1],
            "glasses_enabled": False,
            "accessory_id": ACCESSORY_IDS[-1],
            "glasses_mode": "multi",
        }
        settings, issues = normalize_settings(candidate)
        self.assertEqual(issues, ())
        self.assertFalse(settings.glasses_enabled)
        self.assertEqual(settings.background_id, BACKGROUND_IDS[-1])
        self.assertEqual(settings.accessory_id, ACCESSORY_IDS[-1])
        self.assertEqual(settings.glasses_mode, "multi")

    def test_store_repairs_invalid_file_on_load(self) -> None:
        directory = make_test_directory()
        try:
            path = directory / "settings.json"
            payload = replace(AppSettings(), background_mode="blur").to_dict()
            payload["background_id"] = "missing"
            path.write_text(json.dumps(payload), encoding="utf-8")
            result = SettingsStore(path).load()
            self.assertEqual(result.settings.background_mode, "blur")
            self.assertEqual(result.settings.background_id, BACKGROUND_IDS[0])
            self.assertIn("背景素材", result.warning or "")
        finally:
            remove_test_directory(directory)


if __name__ == "__main__":
    unittest.main()
