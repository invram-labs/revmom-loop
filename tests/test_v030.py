import json
import tempfile
import unittest
from pathlib import Path

import torch
from benchmark_checkpointing import BenchLM
from reproduce_checkpoint_and_bpe import load_or_build_disjoint_bpe_stream
from reproduce_s3 import Tracker, streams


class NewControls(unittest.TestCase):
    def test_segment_gradients(self):
        for family in ("euler", "momentum"):
            for scheme in ("plain", "step", "segment", "nested"):
                torch.manual_seed(972)
                model = BenchLM(
                    family,
                    scheme,
                    vocab_size=16,
                    d=32,
                    n_heads=2,
                    num_iters=13,
                    max_len=32,
                    anchor_every=4,
                    use_bf16=False,
                    bpe_tied_scaling=True,
                )
                x = torch.randint(0, 16, (2, 16))
                loss = model.forward_loss(x, x.roll(1, 1))
                loss.backward()
                grads = torch.cat([p.grad.flatten() for p in model.parameters()])
                if scheme == "plain":
                    gold = grads
                else:
                    torch.testing.assert_close(grads, gold, rtol=1e-5, atol=1e-6)

    def test_missing_corpus_is_never_synthetic(self):
        with tempfile.TemporaryDirectory() as d:
            for directory in (None, Path(d)):
                with self.assertRaises(FileNotFoundError):
                    load_or_build_disjoint_bpe_stream(directory)
        self.assertTrue(
            load_or_build_disjoint_bpe_stream(None, synthetic_selftest=True)[3].startswith("selftest")
        )

    def test_final_eight_preserve_forward_rule(self):
        torch.manual_seed(42)
        model = Tracker()
        x, y = streams(3, 16, 1)
        z = model(x, 16, "trunc8")
        torch.testing.assert_close(z, model(x, 16, "full"))
        torch.testing.assert_close(z, model(x, 16, "reference"))
        self.assertTrue(torch.equal(x[:, 0], y[:, 0]))

    def test_start_marker_separates_identical_prefixes(self):
        torch.manual_seed(42)
        x = torch.arange(6).view(-1, 1).expand(-1, 2)
        original = Tracker()
        torch.manual_seed(42)
        marked = Tracker(bos=True)
        for name, value in original.named_parameters():
            torch.testing.assert_close(value, dict(marked.named_parameters())[name])
        with torch.no_grad():
            before = original(x, 8, "reference")
            torch.testing.assert_close(before[:, 0], before[:, 1], rtol=1e-5, atol=1e-5)
            out = marked(x, 8, "full")
            self.assertEqual(out.shape, (6, 2, 6))
            self.assertTrue(((out[:, 0] - out[:, 1]).abs().amax(-1) > 1e-3).all())
            torch.testing.assert_close(out, marked(x, 8, "reference"))
            torch.testing.assert_close(out, marked(x, 8, "trunc8"))
            longest, _ = streams(1, 128, 900)
            self.assertEqual(marked(longest, 8, "full").shape, (1, 128, 6))
        a = marked(x, 16, "full").square().mean()
        b = marked(x, 16, "reference").square().mean()
        ga, gb = [torch.autograd.grad(loss, marked.bos)[0] for loss in (a, b)]
        self.assertGreater(ga.norm().item(), 1e-6)
        torch.testing.assert_close(ga, gb, rtol=1e-4, atol=1e-6)

    def test_changed_public_manifest_fails_before_tensor_loading(self):
        receipt = Path(__file__).resolve().parents[1] / "receipts" / "public_corpus_manifest.json"
        with tempfile.TemporaryDirectory() as d:
            manifest = json.loads(receipt.read_text())
            manifest["splits"]["train"]["ids_sha256"] = "0" * 64
            (Path(d) / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "differs from the release"):
                load_or_build_disjoint_bpe_stream(Path(d))
