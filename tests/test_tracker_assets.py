import unittest

from airboard.config import MODEL_PATH
from airboard.tracker import ensure_model


class TrackerAssetTests(unittest.TestCase):
    def test_bundled_hand_model_is_available(self):
        self.assertTrue(MODEL_PATH.is_file())
        self.assertGreater(MODEL_PATH.stat().st_size, 1_000_000)
        self.assertEqual(ensure_model(MODEL_PATH), MODEL_PATH)


if __name__ == "__main__":
    unittest.main()
