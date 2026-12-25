import pytest

from scripts.check_no_comments import comment_lines


@pytest.mark.parametrize(
    "source, expected",
    [
        ('#!/usr/bin/env python3\nx = "# text"\n', []),
        ("x = 1\n# note\n", [2]),
        ("x = 1  # note\n", [1]),
        ('def f():\n    """doc"""\n    return 1\n', [2]),
    ],
)
def test_comment_lines(source, expected):
    assert comment_lines(source) == expected
