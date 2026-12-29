import pytest
import torch
from data.tokenize import EOS, FINAL
from data.synthetic import generate
from evaluation.benchmark import grade, benchmark, choose
from minibasil.config import config
from minibasil.inference.decode import decode
from minibasil.inference.policy import Policy
from minibasil.modeling.network import Transformer
from tokenizers import Tokenizer


def test_fixed_adaptive():
    m = Transformer(config("configs/debug.toml")[0])

    def run(depth, policy=None):
        torch.manual_seed(1)
        return decode(m, [1] * 8, 8, depth, policy=policy, commit=2)

    for d in range(1, 5):
        _, s = run(d)
        assert s["layers"] == 4 * (4 + 2 * d) and s["passes"] == 4
    ids, a = run(4, Policy("probability", 0.0))
    assert ids == run(1)[0] and a["loops"] == 4 and a["checks"] == 4
    _, b = run(4, Policy("entropy", 2.0))
    assert b["layers"] == 4 * (1 + 8 + 12)
    assert b["flops"] - b["probe_flops"] == run(4)[1]["flops"]


def test_grade_and_calibration(tmp_path):
    generate(tmp_path, 10, 3)
    tok = Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
    ids = [FINAL, *tok.encode("12").ids, EOS]
    assert grade(tok, ids, "12", False)["correct"]
    assert not grade(tok, ids, "12", True)["complete"]
    assert not grade(tok, [0] + ids, "12", True)["complete"]
    assert not grade(tok, ids[:-1], "12", False)["correct"]
    assert (
        choose(
            {
                "fixed-4": dict(accuracy=0.8, flops=100),
                "early": dict(accuracy=0.77, flops=1),
            }
        )
        == "fixed-4"
    )
    with pytest.raises(ValueError, match="validation only"):
        benchmark(None, None, None, "cpu", "test", 5, 8, True, calibrate=True)
