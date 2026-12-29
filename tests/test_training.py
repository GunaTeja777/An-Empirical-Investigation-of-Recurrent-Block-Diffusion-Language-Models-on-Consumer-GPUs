from dataclasses import replace
import torch
from data.synthetic import generate
from minibasil.config import config
from training.train import train, load_model


def test_resume(tmp_path):
    m, c = config("configs/debug.toml")
    c = replace(c, tokens=1, batch=1, accum=1, checkpointing=True)
    data = tmp_path / "data"
    run = tmp_path / "run"
    generate(data, 30, 10)
    first = train(m, c, data, run, "cpu")
    c = replace(c, tokens=first["tokens"] + 1)
    a = train(m, c, data, run, "cpu", resume=True)
    b = train(m, c, data, tmp_path / "other", "cpu")
    assert a["step"] == b["step"] == 2 and a["loss"] == b["loss"]
    for p, q in zip(
        load_model(run / "last.pt", "cpu")[0].parameters(),
        load_model(tmp_path / "other/last.pt", "cpu")[0].parameters(),
    ):
        assert torch.equal(p, q)
