"""Read-only release checks; never fit a model or read an assessment split."""

import json
from zipfile import ZipFile

import pytest
import torch

from minibasil.inference.bundle import FILES, complete, load_bundle
from minibasil.runtime import digest
from scripts.export_duo import DEFAULT, SOURCE, TOKENIZER


def test_release_rejects_damage_before_loading(tmp_path):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"sha256": {"config.json": "invalid"}})
    )
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum mismatch: config.json"):
        load_bundle(tmp_path)


def test_zipped_duo_is_standalone(tmp_path):
    path = DEFAULT.with_suffix(".zip")
    if not path.is_file():
        pytest.skip("requires the optional 20M release archive")
    with ZipFile(path) as archive:
        names = {
            f"{DEFAULT.name}/{f}"
            for f in (*FILES, "manifest.json", "verification.json")
        }
        assert set(archive.namelist()) == names
        archive.extractall(tmp_path)
    root = tmp_path / DEFAULT.name
    assert digest(root / "tokenizer.json") == TOKENIZER
    report = json.loads((root / "verification.json").read_text())
    assert report["source_sha256"] == SOURCE
    model, tok = load_bundle(root)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) == 14896768
    with pytest.raises(ValueError, match="positive multiple"):
        complete(model, tok, "a")
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        for result in report["results"]:
            if result["device"] == "cpu":
                assert {case["depth"] for case in result["cases"]} == {1, 2, 3, 4}
                for case in result["cases"]:
                    out = complete(
                        model,
                        tok,
                        case["prompt"],
                        seed=case["seed"],
                        depth=case["depth"],
                        budget=16,
                    )
                    assert out["ids"] == case["ids"] and out["text"] == case["text"]
    finally:
        torch.set_num_threads(previous)
