"""Smoke tests with a temporary synthetic adapter. No private data required."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from inference import ROOT, ClassifierRunner, classify, load_classifier, merge_lora_


def make_adapter(folder):
    config = json.loads((ROOT / "config.json").read_text())
    record = {"method": "lora", "classes": ["a", "b", "c"],
              "base_sha256": config["stage2"]["source_sha256"]}
    (folder / "result.json").write_text(json.dumps(record))
    generator = torch.Generator().manual_seed(7)

    def weight(rows, cols):
        return torch.randn(rows, cols, generator=generator) * 0.01

    state = {"head.weight": weight(3, 448)}
    for layer in range(4):
        for name, inputs, outputs in [
            ("qkv", 448, 896), ("out", 448, 448), ("up", 448, 2304), ("down", 1152, 448)
        ]:
            stem = f"net.blocks.{layer}.{name}"
            state[stem + ".a.weight"] = weight(8, inputs)
            state[stem + ".b.weight"] = weight(outputs, 8)
    torch.save(state, folder / "best.pt")


class TestInference(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        make_adapter(self.folder)

    def test_merge_and_batch(self):
        model, labels = load_classifier(self.folder)
        before = model.net.blocks[0].qkv
        expected = before.base.weight + 2 * (before.b.weight @ before.a.weight)
        merge_lora_(model)
        merge_lora_(model)
        torch.testing.assert_close(model.net.blocks[0].qkv.weight, expected)
        runner = ClassifierRunner(model, labels)
        prefixes = [bytes(range(n)) for n in (20, 1, 13, 3, 4)]
        result = [classify(model, labels, row, runner.tokenizer) for row in prefixes]
        self.assertEqual(result, runner.classify(prefixes, batch_size=2, sort_by_length=True))
        self.assertEqual(runner.classify([]), [])
        with self.assertRaises(ValueError):
            runner.classify([b""])
        with self.assertRaises(ValueError):
            ClassifierRunner(model, labels, use_cuda_graphs=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_graph_replay(self):
        net, labels = load_classifier(self.folder, "cuda", merge_lora=True)
        eager = ClassifierRunner(net, labels)
        graphs = ClassifierRunner(net, labels, use_cuda_graphs=True)
        for batch in (1, 32):
            for width in (31, 32, 33):
                x = torch.randint(1, 3000, (batch, width), device="cuda")
                lengths = torch.randint(1, width + 1, (batch,), device="cuda")
                first = graphs.predict_ids(x, lengths)
                saved = first.clone()
                y = torch.randint_like(x, 1, 3000)
                second = graphs.predict_ids(y, lengths)
                self.assertTrue(torch.equal(first, saved))
                self.assertTrue(torch.equal(first, eager.predict_ids(x, lengths)))
                self.assertTrue(torch.equal(second, eager.predict_ids(y, lengths)))
        self.assertEqual(len(graphs._graphs), 4)


if __name__ == "__main__":
    unittest.main()
