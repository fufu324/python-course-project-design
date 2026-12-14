import shutil
import unittest
import uuid

from PIL import Image

from airboard.board_model import BoardModel
from airboard.config import OUTPUT_DIR
from airboard.exporter import export_png, render_board
from airboard.tools import DEFAULT_CUSTOM_COLOR, ToolState


class BoardModelTests(unittest.TestCase):
    def setUp(self):
        self.board = BoardModel()
        self.tools = ToolState()

    def draw_line(self, start=(100, 200), end=(500, 200), points=5):
        self.board.begin_stroke(self.tools.current_tool, start)
        for index in range(1, points):
            t = index / (points - 1)
            self.board.move_stroke((start[0] + (end[0] - start[0]) * t,
                                    start[1] + (end[1] - start[1]) * t))
        self.board.end_stroke()

    def test_stroke_undo_redo_and_clear(self):
        self.draw_line()
        self.assertEqual(len(self.board.strokes), 1)
        self.assertTrue(self.board.can_undo)
        self.assertTrue(self.board.dirty)
        self.assertTrue(self.board.undo())
        self.assertEqual(self.board.strokes, ())
        self.assertTrue(self.board.can_redo)
        self.assertTrue(self.board.redo())
        self.assertEqual(len(self.board.strokes), 1)
        self.assertTrue(self.board.clear())
        self.assertEqual(self.board.strokes, ())
        self.assertTrue(self.board.undo())
        self.assertEqual(len(self.board.strokes), 1)

    def test_new_edit_clears_redo(self):
        self.draw_line()
        self.board.undo()
        self.assertTrue(self.board.can_redo)
        self.draw_line(start=(20, 30), end=(80, 30))
        self.assertFalse(self.board.can_redo)

    def test_reset_discards_history_and_can_be_marked_saved(self):
        self.draw_line()
        self.board.reset()
        self.assertFalse(self.board.can_undo)
        self.assertFalse(self.board.can_redo)
        self.assertEqual(self.board.strokes, ())
        self.assertTrue(self.board.dirty)
        self.board.mark_saved()
        self.assertFalse(self.board.dirty)

    def test_eraser_removes_whole_stroke_and_undo_restores_it(self):
        self.draw_line()
        eraser = self.tools.resolve(5)
        self.assertEqual(eraser.kind, "eraser")
        self.board.begin_stroke(eraser, (250, 220))
        self.board.move_stroke((270, 220))
        self.assertEqual(self.board.strokes, ())
        self.board.end_stroke()
        self.assertTrue(self.board.undo())
        self.assertEqual(len(self.board.strokes), 1)
        self.assertTrue(self.board.redo())
        self.assertEqual(self.board.strokes, ())

    def test_eraser_miss_does_not_create_history(self):
        self.draw_line()
        self.assertTrue(self.board.undo())
        self.board.redo()
        before = len(self.board._undo)
        self.board.begin_stroke(self.tools.resolve(5), (1000, 800))
        self.board.move_stroke((1100, 850))
        self.board.end_stroke()
        self.assertEqual(len(self.board._undo), before)
        self.assertEqual(len(self.board.strokes), 1)

    def test_pointer_jitter_below_threshold_is_not_appended(self):
        self.board.begin_stroke(self.tools.current_tool, (100, 100))
        for offset in (0.5, -0.5, 1.0, -1.0, 1.5, -1.5):
            self.board.move_stroke((100 + offset, 100 - offset / 2))
        self.assertEqual(self.board.active_points, ((100, 100),))
        self.board.end_stroke()
        self.assertEqual(len(self.board.strokes), 1)

    def test_custom_colour_slot_follows_colour_wheel_value(self):
        self.tools.set_custom_color("#123456")
        self.tools.select(3)
        self.assertEqual(self.tools.current_tool.color, "#123456")
        self.tools.select(0)
        self.assertEqual(self.tools.current_tool.color, "#17211D")
        self.assertNotEqual(self.tools.current_tool.color, DEFAULT_CUSTOM_COLOR)


class ExporterTests(unittest.TestCase):
    def test_render_uses_fixed_logical_coordinates(self):
        board = BoardModel()
        tool = ToolState().current_tool
        board.begin_stroke(tool, (200, 200))
        board.move_stroke((800, 200))
        board.move_stroke((1200, 200))
        board.end_stroke()
        image = render_board(board, width=160, height=100, supersample=1)
        self.assertEqual(image.size, (160, 100))
        pixel = image.getpixel((50, 20))
        self.assertGreater(pixel[0], 0)
        self.assertLess(pixel[0], 80)
        self.assertEqual(image.getpixel((5, 5)), (255, 255, 255))

    def test_export_png_supports_unicode_path_and_full_canvas(self):
        board = BoardModel()
        tool = ToolState().current_tool
        board.begin_stroke(tool, (800, 500))
        board.end_stroke()
        directory = OUTPUT_DIR / f"_test_export_{uuid.uuid4().hex}"
        try:
            target = directory / "中文输出" / "白板结果.png"
            saved = export_png(board, target, width=320, height=200)
            self.assertTrue(saved.exists())
            with Image.open(saved) as image:
                self.assertEqual(image.format, "PNG")
                self.assertEqual(image.size, (320, 200))
        finally:
            shutil.rmtree(directory, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
