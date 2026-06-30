"""
Integration tests for main.py CLI — Essay Coherence Checker
"""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

# Ensure the root project directory is on the path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from main import get_input_text, parse_args, print_report


# ─────────────────────────────────────────────
#  Argument Parsing Tests
# ─────────────────────────────────────────────

class TestParseArgs:
    def test_defaults(self):
        with patch("sys.argv", ["main.py"]):
            args = parse_args()
        assert args.method == "bert"
        assert args.threshold == 0.3
        assert args.output == "output.txt"
        assert args.verbose is False
        assert args.file is None

    def test_method_tfidf(self):
        with patch("sys.argv", ["main.py", "--method", "tfidf"]):
            args = parse_args()
        assert args.method == "tfidf"

    def test_threshold_override(self):
        with patch("sys.argv", ["main.py", "--threshold", "0.5"]):
            args = parse_args()
        assert args.threshold == 0.5

    def test_verbose_flag(self):
        with patch("sys.argv", ["main.py", "--verbose"]):
            args = parse_args()
        assert args.verbose is True

    def test_file_argument(self):
        with patch("sys.argv", ["main.py", "--file", "essay.txt"]):
            args = parse_args()
        assert args.file == "essay.txt"

    def test_invalid_method_raises(self):
        with patch("sys.argv", ["main.py", "--method", "gpt"]):
            with pytest.raises(SystemExit):
                parse_args()


# ─────────────────────────────────────────────
#  Input Text Loading Tests
# ─────────────────────────────────────────────

class TestGetInputText:
    def test_reads_from_file(self, tmp_path):
        test_file = tmp_path / "test.txt"
        test_file.write_text("Hello world.", encoding="utf-8")
        result = get_input_text(str(test_file))
        assert "Hello world." in result

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            get_input_text("/nonexistent/path/to/file.txt")
