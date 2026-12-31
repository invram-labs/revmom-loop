"""Prepare a public WikiText-103 byte-BPE subset and run the six-arm experiment.
Install the 'public' optional dependencies and run this script. All shards, token IDs
and tokenizer artifacts stay in the user-selected local directory.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

import torch

REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
ROOT = f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REVISION}/wikitext-103-raw-v1/"
FILES = {
    "train-00000-of-00002.parquet": "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212",
    "validation-00000-of-00001.parquet": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
}
TAG = "wikitext103-raw-v1-byte-bpe-16384-v1"
VOCAB = 16384


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for part in iter(lambda: fp.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def ensure(path, expected, offline):
    if not path.exists():
        if offline:
            raise FileNotFoundError(path)
        tmp = path.with_suffix(".part")
        with urlopen(ROOT + path.name, timeout=120) as resp, tmp.open("wb") as fp:
            for part in iter(lambda: resp.read(1 << 20), b""):
                fp.write(part)
        if sha(tmp) != expected:
            raise ValueError(f"Unexpected download digest for {path.name}")
        tmp.replace(path)
    if sha(path) != expected:
        raise ValueError(f"Unexpected local dataset digest for {path.name}")


def lines(path):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=["text"]):
        for line in batch[0].to_pylist():
            if line and line.strip():
                yield line


def prepare(folder, offline=False):
    import itertools

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import pyarrow
    import tokenizers
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        ensure(folder / name, digest, offline)
    tr, va = [folder / name for name in FILES]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB,
        min_frequency=2,
        show_progress=False,
        special_tokens=["<eol>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(itertools.islice(lines(tr), 32768), trainer=trainer)
    if tok.get_vocab_size() != VOCAB:
        raise RuntimeError(f"Unexpected vocabulary size: {tok.get_vocab_size()}")
    tok.save(str(folder / "tokenizer.json"))
    manifest = dict(
        corpus=TAG,
        source=ROOT,
        revision=REVISION,
        source_sha256=FILES,
        tokenizer_sha256=sha(folder / "tokenizer.json"),
        tokenizer_training_nonempty_lines=32768,
        vocab_size=VOCAB,
        tokenizers=tokenizers.__version__,
        pyarrow=pyarrow.__version__,
        splits={},
    )
    for split, path, count in [("train", tr, 2**21), ("validation", va, 2**16)]:
        ids = []
        for line in lines(path):
            ids.extend(tok.encode(line, add_special_tokens=False).ids)
            ids.append(tok.token_to_id("<eol>"))
            if len(ids) >= count:
                break
        if len(ids) < count:
            raise ValueError(f"Short {split} split")
        stream = torch.tensor(ids[:count], dtype=torch.long)
        torch.save(stream, folder / (split + ".pt"))
        manifest["splits"][split] = dict(
            tokens=count,
            ids_sha256=hashlib.sha256(stream.numpy().astype("<i8", copy=False).tobytes()).hexdigest(),
        )
    expected = Path(__file__).resolve().parent / "receipts" / "public_corpus_manifest.json"
    if manifest != json.loads(expected.read_text()):
        raise ValueError(
            "Public corpus differs from the release. Check the pinned tokenizer and PyArrow versions."
        )
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["splits"]), flush=True)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=Path("local-wikitext103"))
    p.add_argument("--offline", action="store_true", help="Allow only locally cached shards")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Small CPU pipeline check, not a quality result")
    p.add_argument(
        "--cuda-graphs",
        action="store_true",
        help="Capture and check forward/backward on GPU before timing",
    )
    p.add_argument("--out", type=Path, default=Path("public_bpe_results.json"))
    args = p.parse_args()
    if args.cuda_graphs and args.smoke:
        p.error("Use --smoke alone for the CPU test.")
    if not (args.prepare_only or args.smoke or torch.cuda.is_available()):
        p.error("Use a CUDA device for training, or --prepare-only / --smoke on CPU.")
    manifest = prepare(args.dir, args.offline)
    if args.prepare_only:
        return
    from reproduce_checkpoint_and_bpe import run_bpe_convergence_3seed

    if args.smoke:
        torch.set_num_threads(3)
    dev = torch.device("cpu" if args.smoke else "cuda")
    kwargs = (
        dict(seeds=(42,), steps=3, bsz=2, seq_len=32, d=64, n_heads=2, num_iters=4) if args.smoke else {}
    )
    progress = args.out.with_suffix(args.out.suffix + ".progress")
    result = run_bpe_convergence_3seed(
        dev, args.dir, cuda_graphs=args.cuda_graphs, progress_path=progress, **kwargs
    )
    if result["corpus"] != TAG or result["vocab_size"] != VOCAB:
        raise ValueError("Unexpected corpus or tokenizer")
    data = dict(
        smoke=args.smoke,
        cuda_graphs=args.cuda_graphs,
        torch=torch.__version__,
        device="cpu" if args.smoke else torch.cuda.get_device_name(),
        manifest=manifest,
        results=result,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = progress.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.out)
    progress.unlink(missing_ok=True)
    print("Wrote", args.out)


if __name__ == "__main__":
    main()
