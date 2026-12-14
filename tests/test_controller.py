import unittest

from airboard.config import AppConfig
from airboard.controller import EventType, GestureController, GestureMode
from airboard.gestures import GestureObservation
from airboard.wheel import RadialWheel


def obs(
    *,
    palm=(1.0, 1.0),
    tip=(0.9, 0.8),
    scale=0.1,
    pinching=False,
    open_palm=False,
    fist=False,
    aspect=2.0,
    pinch=None,
):
    return GestureObservation(
        aspect=aspect,
        palm_center=palm,
        index_tip=tip,
        hand_scale=scale,
        pinch_ratio=0.2 if pinching else 1.0,
        finger_extended=(open_palm, open_palm, open_palm, open_palm),
        is_pinching=pinching,
        is_open_palm=open_palm,
        is_fist=fist,
        pinch_point=pinch,
    )


class GestureControllerTests(unittest.TestCase):
    def setUp(self):
        self.config = AppConfig()
        self.wheel = RadialWheel(6, self.config)
        self.controller = GestureController(self.wheel, self.config)

    def open_wheel(self, start=0.0):
        self.controller.update(obs(open_palm=True), start)
        events = self.controller.update(obs(open_palm=True), start + 0.60)
        self.assertEqual(events[0].kind, EventType.WHEEL_OPEN)
        self.assertEqual(self.controller.mode, GestureMode.WHEEL_OPEN)

    def test_pinch_point_uses_midpoint_between_thumb_and_index(self):
        events = self.controller.update(
            obs(pinching=True, tip=(0.8, 0.5), pinch=(1.0, 0.6)),
            1.0,
        )
        self.assertEqual(events[0].kind, EventType.STROKE_START)
        self.assertEqual(events[0].point, (800.0, 600.0))

    def test_controller_smooths_stationary_pointer_jitter(self):
        self.controller.update(obs(pinching=True, tip=(0.5, 0.5)), 0.0)
        points = []
        for index in range(1, 31):
            offset = 0.012 if index % 2 else -0.012
            events = self.controller.update(
                obs(pinching=True, tip=(0.5 + offset, 0.5)),
                index / 30.0,
            )
            for event in events:
                if event.kind == EventType.STROKE_MOVE and event.point is not None:
                    points.append(event.point)
        self.assertTrue(points)
        xs = [point[0] for point in points]
        self.assertLess(max(xs) - min(xs), 8.0)

    def test_controller_survives_brief_tracking_loss_during_drawing(self):
        self.controller.update(obs(pinching=True), 0.0)
        self.assertEqual(self.controller.mode, GestureMode.DRAWING)
        self.assertEqual(self.controller.update(None, 0.03), [])
        events = self.controller.update(obs(), 0.06)
        self.assertFalse(any(event.kind == EventType.STROKE_END for event in events))
        self.assertEqual(self.controller.mode, GestureMode.DRAWING)
        self.controller.update(obs(pinching=True), 0.09)
        self.assertEqual(self.controller.mode, GestureMode.DRAWING)
        events = self.controller.update(None, 0.30)
        self.assertEqual(events, [])
        events = self.controller.update(None, 0.49)
        self.assertEqual(events[-1].kind, EventType.STROKE_END)
        self.assertEqual(self.controller.mode, GestureMode.WAITING)

    def test_pinch_draws_and_release_ends_stroke(self):
        events = self.controller.update(obs(pinching=True, tip=(0.8, 0.5)), 1.0)
        self.assertEqual(events[0].kind, EventType.STROKE_START)
        self.assertEqual(events[0].point, (640.0, 500.0))
        events = self.controller.update(obs(pinching=True, tip=(0.7, 0.4)), 1.03)
        self.assertEqual(events[0].kind, EventType.STROKE_MOVE)
        events = self.controller.update(obs(), 1.06)
        self.assertEqual(events[0].kind, EventType.STROKE_END)
        self.assertEqual(self.controller.mode, GestureMode.WAITING)

    def test_palm_hold_progress_and_open_at_six_tenths(self):
        self.assertEqual(self.controller.mode, GestureMode.WAITING)
        self.controller.update(obs(open_palm=True), 0.0)
        self.controller.update(obs(open_palm=True), 0.3)
        self.assertAlmostEqual(self.controller.palm_progress, 0.5, places=3)
        events = self.controller.update(obs(open_palm=True), 0.59)
        self.assertEqual(events, [])
        events = self.controller.update(obs(open_palm=True), 0.60)
        self.assertEqual(events[0].kind, EventType.WHEEL_OPEN)
        self.assertTrue(self.wheel.active)

    def test_early_pinch_cancels_palm_hold_and_starts_drawing(self):
        self.controller.update(obs(open_palm=True), 0.0)
        self.assertEqual(self.controller.mode, GestureMode.PALM_HOLD)
        events = self.controller.update(obs(pinching=True), 0.2)
        self.assertEqual(events[0].kind, EventType.STROKE_START)
        self.assertEqual(self.controller.mode, GestureMode.DRAWING)
        self.assertEqual(self.controller.palm_progress, 0.0)

    def test_hold_interrupted_by_neutral_hand_resets(self):
        self.controller.update(obs(open_palm=True), 0.0)
        self.controller.update(obs(), 0.2)
        self.assertEqual(self.controller.mode, GestureMode.WAITING)
        self.assertEqual(self.controller.palm_progress, 0.0)

    def test_slide_highlights_and_crossing_confirms_once(self):
        self.open_wheel()
        events = self.controller.update(obs(palm=(1.08, 0.95), open_palm=True), 0.8)
        self.assertEqual(events[-1].kind, EventType.WHEEL_TARGET)
        self.assertEqual(events[-1].tool_index, 1)
        events = self.controller.update(obs(palm=(1.16, 0.9), open_palm=True), 0.9)
        self.assertEqual(events[-1].kind, EventType.TOOL_SELECTED)
        self.assertEqual(events[-1].tool_index, 1)
        self.assertEqual(self.controller.mode, GestureMode.WAIT_RESET)

    def test_slide_back_to_center_only_clears_highlight(self):
        self.open_wheel()
        self.controller.update(obs(palm=(1.08, 0.95), open_palm=True), 0.8)
        events = self.controller.update(obs(palm=(1.005, 1.0), open_palm=True), 0.9)
        self.assertEqual(events[-1].kind, EventType.WHEEL_TARGET)
        self.assertIsNone(events[-1].tool_index)
        self.assertEqual(self.controller.mode, GestureMode.WHEEL_OPEN)
        self.assertTrue(self.wheel.active)

    def test_fist_cancels_wheel_without_drawing(self):
        self.open_wheel()
        events = self.controller.update(obs(fist=True), 0.8)
        self.assertEqual(events[-1].kind, EventType.WHEEL_CANCEL)
        self.assertEqual(events[-1].reason, "posture_lost")
        self.assertEqual(self.controller.mode, GestureMode.WAIT_RESET)
        self.assertFalse(any(event.kind == EventType.STROKE_START for event in events))

    def test_tracking_loss_has_short_grace_period(self):
        self.open_wheel()
        self.assertEqual(self.controller.update(None, 0.70), [])
        self.assertEqual(self.controller.mode, GestureMode.WHEEL_OPEN)
        events = self.controller.update(None, 0.76)
        self.assertEqual(events[-1].kind, EventType.WHEEL_CANCEL)
        self.assertEqual(events[-1].reason, "tracking_lost")

    def test_pinching_during_wheel_never_starts_stroke(self):
        self.open_wheel()
        events = self.controller.update(
            obs(palm=(1.16, 0.9), pinching=True, open_palm=True), 0.9
        )
        self.assertFalse(any(event.kind == EventType.STROKE_START for event in events))
        self.assertEqual(self.controller.mode, GestureMode.WAIT_RESET)

    def test_timeout_cancels_without_selection(self):
        self.open_wheel(start=0.0)
        events = self.controller.update(obs(open_palm=True), 10.6)
        self.assertEqual(events[-1].kind, EventType.WHEEL_CANCEL)
        self.assertEqual(events[-1].reason, "timeout")
        self.assertEqual(self.controller.mode, GestureMode.WAIT_RESET)

    def test_holding_palm_after_selection_requires_reset(self):
        self.open_wheel()
        self.controller.update(obs(palm=(1.16, 0.9), open_palm=True), 0.9)
        self.assertEqual(self.controller.mode, GestureMode.WAIT_RESET)
        self.controller.update(obs(open_palm=True), 1.5)
        self.assertEqual(self.controller.mode, GestureMode.WAIT_RESET)
        self.assertFalse(self.wheel.active)
        self.controller.update(obs(fist=True), 1.6)
        self.assertEqual(self.controller.mode, GestureMode.WAITING)
        self.controller.update(obs(open_palm=True), 1.7)
        self.assertEqual(self.controller.mode, GestureMode.PALM_HOLD)

    def test_releasing_pinch_into_open_palm_starts_hold(self):
        self.controller.update(obs(pinching=True), 0.0)
        events = self.controller.update(obs(open_palm=True), 0.1)
        self.assertEqual(events[0].kind, EventType.STROKE_END)
        self.assertEqual(self.controller.mode, GestureMode.PALM_HOLD)


if __name__ == "__main__":
    unittest.main()
