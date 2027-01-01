from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from studio import m3_ui
from studio.catalog import ACCESSORIES, BACKGROUNDS
from studio.collage import COLLAGE_TEMPLATES
from studio.m3_collage import CollageDraft
from studio.frames import FRAME_STYLES, FRAME_TYPES, get_frame_type, styles_for_type
from studio.settings import AppSettings

SCENE_SIZE = (1280, 902)


def _hotspots(scene: m3_ui.Scene) -> dict[str, m3_ui.Hotspot]:
    return {hotspot.id: hotspot for hotspot in scene.hotspots}


def _capture_scene(
    *,
    style_id: str = "cherry",
    slot_paths: list[Path | None] | None = None,
    filled: int = 0,
    worker_state: str = "running",
    countdown_remaining: int | None = None,
    burst_active: bool = False,
    burst_count: int = 0,
    capture_pending: bool = False,
    settings: AppSettings | None = None,
    deck_tab: str = "background",
    deck_scroll: int = 0,
    selected_slot: int | None = None,
    replacement_slot: int | None = None,
) -> tuple[m3_ui.Scene, int]:
    return m3_ui.build_capture_scene(
        style_id=style_id,
        slot_paths=slot_paths or [],
        filled=filled,
        worker_state=worker_state,
        countdown_remaining=countdown_remaining,
        burst_active=burst_active,
        burst_count=burst_count,
        capture_pending=capture_pending,
        settings=settings or AppSettings(),
        deck_tab=deck_tab,
        deck_scroll=deck_scroll,
        recent_paths=[],
        photo_count=filled,
        hint_text="短按单拍 · 长按连拍 · 点击已拍槽位可重拍此张",
        selected_slot=selected_slot,
        replacement_slot=replacement_slot,
    )


class M3SceneTests(unittest.TestCase):
    def test_collage_layout_empty_filled_and_locked_controls(self) -> None:
        draft = CollageDraft("capture")
        for template in COLLAGE_TEMPLATES:
            draft.switch(template)
            draft.clear()
            scene = m3_ui.build_collage_scene(draft, [])
            self.assertEqual(scene.image.size, SCENE_SIZE)
            controls = _hotspots(scene)
            self.assertTrue(controls["collage_local"].enabled)
            self.assertFalse(controls["collage_save"].enabled)
            self.assertFalse(controls["collage_delete"].enabled)
            self.assertFalse(controls["collage_zoom"].enabled)
            for i in range(len(template.openings)):
                left, top, right, bottom = controls[f"collage_slot:{i}"].box
                self.assertTrue(105 < left < right < 651 and 182 < top < bottom < 768)
                draft.replace(Path("test.png"), Image.new("RGB", (90, 60), "red"))
            ready = _hotspots(m3_ui.build_collage_scene(draft, []))
            self.assertTrue(ready["collage_save"].enabled)
            self.assertTrue(ready["collage_zoom"].enabled)
            busy = m3_ui.build_collage_scene(draft, [], busy="正在保存拼贴…")
            self.assertTrue(all(not h.enabled for h in busy.hotspots))

    def test_frame_parity_catalog_keeps_nine_backgrounds_and_eight_ar_items(self) -> None:
        self.assertEqual(len(BACKGROUNDS), 9)
        self.assertEqual(len(ACCESSORIES), 8)
        self.assertTrue(all(option.path.is_file() for option in BACKGROUNDS))
        self.assertTrue(all(option.path.is_file() for option in ACCESSORIES))

    def test_home_guide_type_and_style_scenes_have_fixed_canvas_and_hotspots(self) -> None:
        home = m3_ui.build_home_scene()
        self.assertEqual(home.image.size, SCENE_SIZE)
        home_hotspots = _hotspots(home)
        self.assertTrue(home_hotspots["home_start"].enabled)
        self.assertTrue(
            {"global_help", "global_sound", "global_close"} <= set(home_hotspots)
        )

        guide = m3_ui.build_guide_scene()
        self.assertEqual(guide.image.size, SCENE_SIZE)
        guide_hotspots = _hotspots(guide)
        self.assertTrue({"guide_back", "guide_ack"} <= set(guide_hotspots))

        type_scene = m3_ui.build_frame_type_scene(selected_type_id="solo")
        self.assertEqual(type_scene.image.size, SCENE_SIZE)
        type_hotspots = _hotspots(type_scene)
        self.assertTrue({"type:solo", "select", "type_next"} <= set(type_hotspots))
        self.assertFalse(type_hotspots["type_prev"].enabled)
        self.assertTrue(type_hotspots["type_next"].enabled)

        style_scene = m3_ui.build_frame_style_scene(
            type_id="duo",
            selected_style_id="cherry",
        )
        self.assertEqual(style_scene.image.size, SCENE_SIZE)
        style_hotspots = _hotspots(style_scene)
        self.assertTrue({"style:cherry", "enter"} <= set(style_hotspots))
        self.assertNotIn("style_prev", style_hotspots)

    def test_type_carousel_reaches_multi_and_style_carousel_reaches_last_solo(self) -> None:
        max_type = m3_ui.max_type_scroll(len(FRAME_TYPES))
        self.assertGreater(max_type, 0)
        type_scene = m3_ui.build_frame_type_scene(
            selected_type_id="solo",
            scroll=max_type,
        )
        type_hotspots = _hotspots(type_scene)
        self.assertIn("type:multi", type_hotspots)
        self.assertTrue(type_hotspots["type_prev"].enabled)
        self.assertFalse(type_hotspots["type_next"].enabled)

        max_style = m3_ui.max_style_scroll(len(styles_for_type("solo")))
        self.assertGreater(max_style, 0)
        style_scene = m3_ui.build_frame_style_scene(
            type_id="solo",
            selected_style_id="moba",
            scroll=max_style,
        )
        style_hotspots = _hotspots(style_scene)
        self.assertIn("style:moba", style_hotspots)
        self.assertTrue(style_hotspots["style_prev"].enabled)
        self.assertFalse(style_hotspots["style_next"].enabled)

    def test_capture_scene_has_controls_for_running_countdown_burst_and_complete(self) -> None:
        running, resolved = _capture_scene()
        self.assertEqual(running.image.size, SCENE_SIZE)
        self.assertEqual(resolved, 0)
        running_ids = _hotspots(running)
        self.assertTrue(running_ids["capture_primary"].enabled)
        self.assertTrue(
            {
                "gesture_toggle",
                "person_toggle",
                "deck_tab:background",
                "deck_tab:effects",
                "deck_tab:person",
                "mode:original",
                "mode:blur",
                "deck_next",
                "all_photos",
                "collage",
            }
            <= set(running_ids)
        )

        countdown, _ = _capture_scene(countdown_remaining=3)
        self.assertTrue(_hotspots(countdown)["capture_primary"].enabled)
        self.assertFalse(_hotspots(countdown)["mode:original"].enabled)

        burst, _ = _capture_scene(
            filled=1,
            burst_active=True,
            burst_count=2,
        )
        self.assertTrue(_hotspots(burst)["capture_primary"].enabled)
        self.assertFalse(_hotspots(burst)["deck_tab:effects"].enabled)

        pending, _ = _capture_scene(capture_pending=True)
        self.assertFalse(_hotspots(pending)["capture_primary"].enabled)
        for scene in (countdown, burst, pending):
            self.assertFalse(_hotspots(scene)["collage"].enabled)

        complete, _ = _capture_scene(filled=2)
        self.assertTrue(_hotspots(complete)["capture_primary"].enabled)

    def test_capture_deck_scrolls_to_all_nine_backgrounds(self) -> None:
        settings = AppSettings(background_id="cream_backdrop", background_mode="replace")
        deck_scroll = max(0, 2 + len(BACKGROUNDS) - 6)
        scene, resolved = _capture_scene(settings=settings, deck_scroll=deck_scroll)
        hotspots = _hotspots(scene)
        self.assertEqual(resolved, deck_scroll)
        self.assertTrue(hotspots["bg:cream_backdrop"].enabled)
        self.assertTrue(hotspots["deck_prev"].enabled)
        self.assertFalse(hotspots["deck_next"].enabled)

    def test_preview_images_fill_fixed_box_in_every_capture_state(self) -> None:
        live = np.full((90, 160, 3), (90, 140, 180), dtype=np.uint8)
        slots: list[np.ndarray | None] = [None, live]
        common = {
            "style_id": "cherry",
            "live_image": live,
            "slot_images": slots,
            "countdown_remaining": None,
            "burst_active": False,
            "burst_count": 0,
            "complete": False,
            "flash_alpha": 0.0,
            "placeholder_text": None,
        }
        default = m3_ui.build_preview_image(**common)
        countdown = m3_ui.build_preview_image(
            **{**common, "countdown_remaining": 3}
        )
        burst = m3_ui.build_preview_image(
            **{**common, "burst_active": True, "burst_count": 2}
        )
        complete = m3_ui.build_preview_image(**{**common, "complete": True})
        flash = m3_ui.build_preview_image(**{**common, "flash_alpha": 0.9})
        placeholder = m3_ui.build_preview_image(
            **{**common, "live_image": None, "placeholder_text": "等待画面"}
        )
        for name, image in (
            ("default", default),
            ("countdown", countdown),
            ("burst", burst),
            ("complete", complete),
            ("flash", flash),
            ("placeholder", placeholder),
        ):
            with self.subTest(state=name):
                self.assertEqual(image.size, m3_ui.PREVIEW_SIZE)
                self.assertEqual(image.mode, "RGBA")
                self.assertGreater(len(image.tobytes()), 0)
        self.assertNotEqual(default.tobytes(), countdown.tobytes())
        self.assertNotEqual(default.tobytes(), burst.tobytes())
        self.assertNotEqual(default.tobytes(), complete.tobytes())
        self.assertNotEqual(default.tobytes(), flash.tobytes())

    def test_result_scene_exposes_collage_retake_and_home_actions(self) -> None:
        result = Image.new("RGB", (400, 300), (220, 150, 170))
        scene = m3_ui.build_result_scene(
            result_image=result,
            frame_label="双格 · 樱桃",
            saved_name="framed_test.png",
        )
        self.assertEqual(scene.image.size, SCENE_SIZE)
        ids = _hotspots(scene)
        self.assertTrue(
            {
                "result_collage",
                "result_folder",
                "result_retake_single",
                "result_retake",
                "result_home",
                "global_back",
            }
            <= set(ids)
        )
        single_box = ids["result_retake_single"].box
        group_box = ids["result_retake"].box
        self.assertLess(single_box[2], group_box[0])
        self.assertEqual(single_box[1], group_box[1])
        self.assertEqual(single_box[3], group_box[3])
        for upper, lower in (
            ("result_collage", "result_folder"),
            ("result_folder", "result_retake_single"),
            ("result_retake_single", "result_home"),
        ):
            self.assertLess(ids[upper].box[3], ids[lower].box[1])
        self.assertTrue(all(ids[name].enabled for name in ids))

class M3SlotSelectionSceneTests(unittest.TestCase):
    def test_capture_slots_expose_only_filled_selectable_hotspots(self) -> None:
        paths: list[Path | None] = [Path("slot0.png"), None]
        scene, _ = _capture_scene(filled=1, slot_paths=paths)
        ids = _hotspots(scene)
        self.assertTrue(ids["slot:0"].enabled)
        self.assertNotIn("slot:1", ids)
        self.assertNotIn("retake_selected", ids)
        self.assertNotIn("clear_selection", ids)

        selected, _ = _capture_scene(
            filled=2,
            slot_paths=[Path("slot0.png"), Path("slot1.png")],
            selected_slot=0,
        )
        selected_ids = _hotspots(selected)
        self.assertTrue(selected_ids["slot:0"].enabled)
        self.assertTrue(selected_ids["slot:1"].enabled)
        self.assertTrue(selected_ids["retake_selected"].enabled)
        self.assertTrue(selected_ids["clear_selection"].enabled)
        self.assertTrue(selected_ids["capture_primary"].enabled)

        armed, _ = _capture_scene(
            filled=2,
            slot_paths=[Path("slot0.png"), Path("slot1.png")],
            selected_slot=0,
            replacement_slot=0,
        )
        armed_ids = _hotspots(armed)
        self.assertTrue(armed_ids["capture_primary"].enabled)
        self.assertTrue(armed_ids["cancel_replacement"].enabled)
        self.assertTrue(armed_ids["clear_selection"].enabled)
        self.assertNotIn("retake_selected", armed_ids)
        self.assertFalse(armed_ids["slot:0"].enabled)
        self.assertFalse(armed_ids["slot:1"].enabled)
        self.assertNotEqual(selected.image.tobytes(), armed.image.tobytes())

    def test_slot_selection_and_retake_controls_lock_during_capture_activity(self) -> None:
        paths = [Path("slot0.png"), Path("slot1.png")]
        cases = (
            {"countdown_remaining": 3},
            {"burst_active": True, "burst_count": 2},
            {"capture_pending": True},
        )
        for overrides in cases:
            with self.subTest(**{key: str(value) for key, value in overrides.items()}):
                scene, _ = _capture_scene(
                    filled=2,
                    slot_paths=paths,
                    selected_slot=0,
                    **overrides,
                )
                ids = _hotspots(scene)
                self.assertFalse(ids["slot:0"].enabled)
                self.assertFalse(ids["retake_selected"].enabled)
                self.assertFalse(ids["clear_selection"].enabled)
                armed, _ = _capture_scene(
                    filled=2,
                    slot_paths=paths,
                    selected_slot=0,
                    replacement_slot=0,
                    **overrides,
                )
                armed_ids = _hotspots(armed)
                self.assertFalse(armed_ids["slot:0"].enabled)
                self.assertFalse(armed_ids["cancel_replacement"].enabled)
                self.assertFalse(armed_ids["clear_selection"].enabled)

    def test_every_frame_exposes_slot_boxes_inside_preview_for_selection(self) -> None:
        left, top, right, bottom = m3_ui.PREVIEW_BOX
        self.assertEqual(len(FRAME_STYLES), 22)
        for style in FRAME_STYLES:
            boxes = m3_ui.capture_slot_boxes(style.id)
            expected = get_frame_type(style.type_id).slot_count
            with self.subTest(style=style.id):
                self.assertEqual(len(boxes), expected)
                for box in boxes:
                    self.assertGreaterEqual(box[0], left)
                    self.assertGreaterEqual(box[1], top)
                    self.assertLessEqual(box[2], right)
                    self.assertLessEqual(box[3], bottom)
                    self.assertGreater(box[2] - box[0], 20)
                    self.assertGreater(box[3] - box[1], 20)

    def test_highlights_follow_centered_photo_hit_boxes(self) -> None:
        from unittest.mock import patch

        live = np.full((90, 160, 3), 120, dtype=np.uint8)
        x, y = m3_ui.PREVIEW_BOX[:2]
        for style in FRAME_STYLES:
            boxes = m3_ui.capture_slot_boxes(style.id)
            for index, (l, t, r, b) in enumerate(boxes):
                with self.subTest(style=style.id, slot=index):
                    armed = index % 2 == 0
                    with patch.object(m3_ui, "_draw_slot_highlight") as highlight:
                        m3_ui.build_preview_image(
                            style_id=style.id, live_image=live, slot_images=[live] * len(boxes),
                            countdown_remaining=None, burst_active=False, burst_count=0,
                            complete=True, selected_slot=index, replacement_slot=index if armed else None,
                        )
                    self.assertEqual(highlight.call_args.args[1], (l-x, t-y, r-x, b-y))

    def test_preview_highlight_distinguishes_selected_and_armed_slots(self) -> None:
        live = np.full((90, 160, 3), (90, 140, 180), dtype=np.uint8)
        other = np.full((90, 160, 3), (190, 110, 130), dtype=np.uint8)
        common = {
            "style_id": "cherry",
            "live_image": live,
            "slot_images": [live, other],
            "countdown_remaining": None,
            "burst_active": False,
            "burst_count": 0,
            "complete": True,
        }
        plain = m3_ui.build_preview_image(**common)
        selected = m3_ui.build_preview_image(**common, selected_slot=1)
        armed = m3_ui.build_preview_image(
            **common,
            selected_slot=1,
            replacement_slot=1,
        )
        hovered = m3_ui.build_preview_image(**common, hover_slot=0)
        self.assertEqual(selected.size, m3_ui.PREVIEW_SIZE)
        self.assertNotEqual(plain.tobytes(), selected.tobytes())
        self.assertNotEqual(selected.tobytes(), armed.tobytes())
        self.assertNotEqual(plain.tobytes(), hovered.tobytes())
