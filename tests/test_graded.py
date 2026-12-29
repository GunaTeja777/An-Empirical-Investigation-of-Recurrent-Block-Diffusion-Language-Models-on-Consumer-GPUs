from collections import Counter
from data.graded import generate, carry, LEVELS, SIZES
from data.synthetic import read, verify
from experiments.baseline import rank
from scripts.baseline_report import dependence
from tokenizers import Tokenizer
import pytest
from pathlib import Path


def test_operations_and_ranking():
    assert not carry(43, 25) and carry(48, 25) and carry(450, 560)

    def item(em, digit):
        return dict(
            validation=dict(exact=em, digit_accuracy=digit, complete=1.0), lr=0.001
        )

    assert rank(item(0.05, 0.1)) > rank(item(0.0, 0.9))


def test_rotation_excludes_self_and_preserves_grade():
    rows = [{"answer": x, "prediction": x} for x in ("12", "13", "14")]
    stats = dependence({"add": rows, "sub": [dict(r, prediction="12") for r in rows]})
    assert stats["rotations"] == 2
    assert stats["rotated_mean_hits"] == 1
    assert stats["rotated_mean_digit"] == pytest.approx(7 / 12)


def test_graded(tmp_path):
    path = Path("runs/arithmetic/data/single/tokenizer.json")
    if not path.exists():
        pytest.skip("requires original tokenizer")
    generate(tmp_path / "graded", Tokenizer.from_file(str(path)))
    seen = set()
    for part, n in SIZES.items():
        rows = read(tmp_path / "graded", part)
        assert Counter(r["level"] for r in rows) == {level: n for level in LEVELS}
        assert len({r["id"] for r in rows}) == len(rows)
        for r in rows:
            assert verify(r) and r["id"] not in seen
            seen.add(r["id"])
            a, b = r["args"][:2]
            if r["kind"] == "add":
                assert carry(a, b) == r["level"].endswith("carry")
            if r["kind"] == "subtract":
                assert a >= b and carry(a - b, b) == r["level"].endswith("borrow")
            assert r["alternate"] == (part == "ood_template")
