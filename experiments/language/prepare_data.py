"""Prepare token IDs locally. No source texts or token streams are in the results packet."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from reproduce_public_bpe import FILES, lines, prepare, sha

OFFSET = 65536
N = 131072


def tensor_hash(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path("wiki-source"))
    p.add_argument("--out", type=Path, default=Path("prepared"))
    p.add_argument("--existing", action="store_true", help="Use the prepared public dataset")
    args = p.parse_args()
    d = args.source
    if not args.existing:
        prepare(d)
    m = json.loads((d / "manifest.json").read_text())
    assert m == json.loads((Path(__file__).parent / "receipts/public_corpus_manifest.json").read_text())
    assert sha(d / "tokenizer.json") == m["tokenizer_sha256"]
    train = torch.load(d / "train.pt", map_location="cpu", weights_only=True)
    assert tensor_hash(train) == m["splits"]["train"]["ids_sha256"]
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    path = d / list(FILES)[1]
    assert sha(path) == FILES[path.name]
    ids = []
    for row in lines(path):
        ids.extend(tok.encode(row, add_special_tokens=False).ids)
        ids.append(tok.token_to_id("<eol>"))
        if len(ids) >= OFFSET + N + 1:
            break
    assert len(ids) >= OFFSET + N + 1, len(ids)
    assert (
        tensor_hash(torch.tensor(ids[:OFFSET], dtype=torch.long))
        == m["splits"]["validation"]["ids_sha256"]
    )
    valid = torch.tensor(ids[OFFSET : OFFSET + N + 1], dtype=torch.long)
    args.out.mkdir(exist_ok=True, parents=True)
    info = dict(
        source=m["corpus"], revision=m["revision"], validation_offset=OFFSET, validation_targets=N
    )
    for k, v in [("train", train), ("heldout", valid)]:
        assert 0 <= v.min() and v.max() < 16384
        info[k] = dict(ids=v.numel(), sha256=tensor_hash(v))
        torch.save(v.to(torch.int16), args.out / (k + ".pt"))
    (args.out / "data.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
