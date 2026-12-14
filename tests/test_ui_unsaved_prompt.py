import unittest
import shutil
import uuid
from types import SimpleNamespace
from unittest.mock import patch

from airboard.board_model import BoardModel
from airboard.config import OUTPUT_DIR
from airboard.tools import ToolState
from airboard.ui import AirBoardApp


def dirty_board():
    board = BoardModel()
    tool = ToolState().current_tool
    board.begin_stroke(tool, (50, 50))
    board.end_stroke()
    return board


def new_board_app(save_result=True):
    board = dirty_board()
    return SimpleNamespace(
        board=board,
        controller=SimpleNamespace(reset=lambda: []),
        root=None,
        _apply_events=lambda _events: None,
        _redraw_board=lambda: None,
        _refresh_controls=lambda: None,
        _show_toast=lambda _text: None,
        _save_png=lambda: save_result,
    )


class UnsavedNewBoardPromptTests(unittest.TestCase):
    def test_cancel_keeps_current_board(self):
        app = new_board_app()
        with patch("airboard.ui.messagebox.askyesnocancel", return_value=None):
            AirBoardApp._new_board(app)
        self.assertTrue(app.board.strokes)
        self.assertTrue(app.board.dirty)

    def test_yes_aborts_when_save_is_cancelled(self):
        app = new_board_app(save_result=False)
        with patch("airboard.ui.messagebox.askyesnocancel", return_value=True):
            AirBoardApp._new_board(app)
        self.assertTrue(app.board.strokes)
        self.assertTrue(app.board.dirty)

    def test_yes_resets_after_successful_save(self):
        app = new_board_app(save_result=True)
        with patch("airboard.ui.messagebox.askyesnocancel", return_value=True):
            AirBoardApp._new_board(app)
        self.assertEqual(app.board.strokes, ())
        self.assertFalse(app.board.dirty)

    def test_no_resets_without_saving(self):
        app = new_board_app(save_result=True)
        save_calls = []
        app._save_png = lambda: save_calls.append(True) or True
        with patch("airboard.ui.messagebox.askyesnocancel", return_value=False):
            AirBoardApp._new_board(app)
        self.assertEqual(save_calls, [])
        self.assertEqual(app.board.strokes, ())
        self.assertFalse(app.board.dirty)


class SavePngResultTests(unittest.TestCase):
    def test_cancelled_save_dialog_returns_false(self):
        app = SimpleNamespace(
            board=BoardModel(),
            root=None,
            _refresh_controls=lambda: None,
            _show_toast=lambda _text: None,
        )
        with patch("airboard.ui.filedialog.asksaveasfilename", return_value=""):
            self.assertFalse(AirBoardApp._save_png(app))

    def test_successful_save_returns_true_and_marks_clean(self):
        board = dirty_board()
        app = SimpleNamespace(
            board=board,
            root=None,
            _refresh_controls=lambda: None,
            _show_toast=lambda _text: None,
        )
        directory = OUTPUT_DIR / f"_test_ui_save_{uuid.uuid4().hex}"
        target = directory / "board.png"
        try:
            with patch(
                "airboard.ui.filedialog.asksaveasfilename", return_value=str(target)
            ):
                self.assertTrue(AirBoardApp._save_png(app))
        finally:
            shutil.rmtree(directory, ignore_errors=True)
        self.assertFalse(board.dirty)


if __name__ == "__main__":
    unittest.main()
