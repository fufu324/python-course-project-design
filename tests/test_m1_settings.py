from __future__ import annotations

import json
import unittest
from dataclasses import replace

from studio.catalog import ACCESSORY_IDS, BACKGROUND_IDS
from studio.settings import (
    AppSettings,
    SettingsStore,
    active_accessory_ids,
    selected_accessory_ids,
    normalize_settings,
)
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
                countdown_seconds=5,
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

    def test_invalid_countdown_values_fall_back_and_are_reported(self) -> None:
        for value in (1, 4, -3, "3", True, None, 3.0):
            with self.subTest(value=value):
                settings, issues = normalize_settings({"countdown_seconds": value})
                self.assertEqual(settings.countdown_seconds, 0)
                self.assertIn("倒计时设置", issues)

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


    def test_combined_accessories_round_trip_and_legacy_settings_stay_single(self) -> None:
        directory = make_test_directory()
        try:
            path = directory / "settings.json"
            store = SettingsStore(path)
            combined = AppSettings(
                accessory_id="round",
                extra_accessory_ids=("beret", "floral"),
            )

            self.assertEqual(store.save(combined), combined)
            self.assertEqual(store.load().settings, combined)
            self.assertEqual(
                active_accessory_ids(combined),
                ("round", "beret", "floral"),
            )

            legacy = AppSettings().to_dict()
            legacy.pop("extra_accessory_ids")
            legacy.pop("disabled_accessory_categories")
            path.write_text(json.dumps(legacy), encoding="utf-8")
            loaded = store.load()
            self.assertEqual(loaded.settings.extra_accessory_ids, ())
            self.assertEqual(loaded.settings.disabled_accessory_categories, ())
            self.assertIsNone(loaded.warning)
        finally:
            remove_test_directory(directory)

    def test_invalid_combined_accessories_are_cleaned_and_reported(self) -> None:
        candidate = {
            "accessory_id": "round",
            "extra_accessory_ids": [
                "beret",
                "party_hat",
                "floral",
                "round",
                "missing",
                3,
            ],
        }

        settings, issues = normalize_settings(candidate)

        self.assertEqual(settings.extra_accessory_ids, ("beret", "floral"))
        self.assertTrue(any(issue.startswith("AR ") for issue in issues))

    def test_category_switch_disables_only_the_matching_selected_effect(self) -> None:
        directory = make_test_directory()
        try:
            path = directory / "settings.json"
            store = SettingsStore(path)
            settings = AppSettings(
                accessory_id="floral",
                extra_accessory_ids=("party_hat", "round"),
                disabled_accessory_categories=("hat",),
            )

            saved = store.save(settings)
            self.assertEqual(saved, settings)
            self.assertEqual(store.load().settings, settings)
            self.assertEqual(
                selected_accessory_ids(settings),
                ("floral", "party_hat", "round"),
            )
            self.assertEqual(
                active_accessory_ids(settings),
                ("floral", "round"),
            )
        finally:
            remove_test_directory(directory)

    def test_invalid_category_switch_values_are_cleaned_and_reported(self) -> None:
        settings, issues = normalize_settings(
            {"disabled_accessory_categories": ["hat", "hat", "missing", 3]}
        )

        self.assertEqual(settings.disabled_accessory_categories, ("hat",))
        self.assertTrue(any("分类开关" in issue for issue in issues))

if __name__ == "__main__":
    unittest.main()
