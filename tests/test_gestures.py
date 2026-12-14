import unittest
from types import SimpleNamespace

from airboard.gestures import GestureAnalyzer, HandFeatures, extract_features


def features(scores=(175, 175, 175, 175), ratio=1.0):
    return HandFeatures(
        aspect=1.0,
        palm_center=(0.5, 0.5),
        index_tip=(0.4, 0.4),
        hand_scale=0.1,
        pinch_ratio=ratio,
        finger_scores=tuple(scores),
    )


def fake_landmarks(*, thumb_tip=(0.45, 0.55)):
    points = [(0.5, 0.8)] * 21
    points[4] = thumb_tip
    points[5:9] = [(0.42, 0.55), (0.40, 0.48), (0.39, 0.43), (0.38, 0.39)]
    points[9:13] = [(0.50, 0.52), (0.50, 0.42), (0.50, 0.34), (0.50, 0.26)]
    points[13:17] = [(0.57, 0.54), (0.59, 0.45), (0.60, 0.38), (0.61, 0.32)]
    points[17:21] = [(0.63, 0.57), (0.67, 0.50), (0.69, 0.44), (0.70, 0.40)]
    return [SimpleNamespace(x=x, y=y) for x, y in points]


class GestureAnalyzerTests(unittest.TestCase):
    def test_open_palm_requires_all_four_non_thumb_fingers(self):
        analyzer = GestureAnalyzer()
        obs = analyzer.update(features())
        self.assertTrue(obs.is_open_palm)
        self.assertFalse(obs.is_fist)
        self.assertFalse(obs.is_pinching)

        analyzer.reset()
        obs = analyzer.update(features((175, 175, 175, 90)))
        self.assertFalse(obs.is_open_palm)
        self.assertFalse(obs.is_fist)

    def test_finger_hysteresis(self):
        analyzer = GestureAnalyzer()
        self.assertTrue(analyzer.update(features((170, 170, 170, 170))).finger_extended[0])
        self.assertTrue(analyzer.update(features((140, 140, 140, 140))).finger_extended[0])
        self.assertFalse(analyzer.update(features((120, 120, 120, 120))).finger_extended[0])
        self.assertFalse(analyzer.update(features((150, 150, 150, 150))).finger_extended[0])
        self.assertTrue(analyzer.update(features((160, 160, 160, 160))).finger_extended[0])

    def test_pinch_requires_confirmation_and_release_hysteresis(self):
        analyzer = GestureAnalyzer()
        # Middle finger stays extended, which distinguishes a pen pinch from a fist.
        pose = features((120, 175, 110, 100), ratio=0.2)
        first = analyzer.update(pose)
        self.assertFalse(first.is_pinching)
        second = analyzer.update(pose)
        self.assertTrue(second.is_pinching)
        # Between the two thresholds the pinch is held, not toggled.
        self.assertTrue(analyzer.update(features((120, 175, 110, 100), ratio=0.42)).is_pinching)
        self.assertTrue(analyzer.update(features((120, 175, 110, 100), ratio=0.6)).is_pinching)
        self.assertTrue(analyzer.update(features((120, 175, 110, 100), ratio=0.6)).is_pinching)
        self.assertTrue(analyzer.update(features((120, 175, 110, 100), ratio=0.6)).is_pinching)
        self.assertFalse(analyzer.update(features((120, 175, 110, 100), ratio=0.6)).is_pinching)

    def test_pinch_survives_curled_fingers_while_tips_stay_together(self):
        analyzer = GestureAnalyzer()
        pinched = features((120, 175, 110, 100), ratio=0.2)
        analyzer.update(pinched)
        self.assertTrue(analyzer.update(pinched).is_pinching)
        curled = features((90, 90, 90, 90), ratio=0.2)
        for _ in range(6):
            observation = analyzer.update(curled)
            self.assertTrue(observation.is_fist)
            self.assertTrue(observation.is_pinching)

    def test_fist_never_triggers_pinch(self):
        analyzer = GestureAnalyzer()
        fist = features((90, 90, 90, 90), ratio=0.1)
        for _ in range(5):
            obs = analyzer.update(fist)
            self.assertTrue(obs.is_fist)
            self.assertFalse(obs.is_pinching)

    def test_missing_hand_resets_state(self):
        analyzer = GestureAnalyzer()
        pose = features((120, 175, 110, 100), ratio=0.2)
        analyzer.update(pose)
        self.assertTrue(analyzer.update(pose).is_pinching)
        self.assertIsNone(analyzer.update(None))
        self.assertFalse(analyzer.update(pose).is_pinching)

    def test_landmark_features_drive_open_palm_and_pinch(self):
        analyzer = GestureAnalyzer()
        open_features = extract_features(fake_landmarks(), aspect=1.0)
        self.assertIsNotNone(open_features)
        observation = analyzer.update(open_features)
        self.assertTrue(observation.is_open_palm)
        self.assertFalse(observation.is_pinching)

        analyzer.reset()
        pinched = fake_landmarks(thumb_tip=(0.39, 0.40))
        pinched_features = extract_features(pinched, aspect=1.0)
        self.assertIsNotNone(pinched_features)
        self.assertLess(pinched_features.pinch_ratio, 0.34)
        self.assertFalse(analyzer.update(pinched_features).is_pinching)
        observation = analyzer.update(pinched_features)
        self.assertTrue(observation.is_pinching)
        self.assertEqual(observation.pointer(), observation.pinch_point)
        self.assertNotEqual(observation.pinch_point, observation.index_tip)


if __name__ == "__main__":
    unittest.main()
