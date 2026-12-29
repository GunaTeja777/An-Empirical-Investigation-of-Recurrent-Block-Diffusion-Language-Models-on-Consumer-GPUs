from tokenizers import Tokenizer
from data.synthetic import generate, read, SPLITS, verify
from data.tokenize import encode, batch, REPLY


def test_splits(tmp_path):
    generate(tmp_path, 90, 18)
    before = (tmp_path / "manifest.json").read_bytes()
    generate(tmp_path, 90, 18)
    assert before == (tmp_path / "manifest.json").read_bytes()
    rows = [row for s in SPLITS for row in read(tmp_path, s)]
    assert (
        len(rows)
        == len({row["id"] for row in rows})
        == len({row["question"] for row in rows})
    )
    assert all(map(verify, rows)) and not verify(dict(rows[0], answer="wrong"))
    tok = Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
    assert tok.get_vocab_size() == 4096
    text = "123+45=168/7×2≤99"
    assert len(tok.encode(text).ids) == len(text)
    assert tok.decode(tok.encode(text).ids) == text
    pairs = [encode(tok, row, 8, "sft") for row in rows]
    x, mask = batch(pairs, 128, "cpu")
    for i, (ids, start) in enumerate(pairs):
        assert not start % 8 and ids[start - 1] == REPLY
        assert mask[i].sum() == len(ids) - start
        assert not mask[i, :start].any()
