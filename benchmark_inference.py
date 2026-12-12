"""Time a local Preamble-10M classifier on 256 hex-encoded flow prefixes."""
import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from inference import ClassifierRunner, load_classifier


def prepare(runner, prefixes, batch_size, sort):
    encodings = runner.tokenizer.encode_batch(
        [p[:512].decode("latin1") for p in prefixes], add_special_tokens=False
    )
    ids = [item.ids for item in encodings]
    order = list(range(len(ids)))
    if sort:
        order.sort(key=lambda i: len(ids[i]))
    batches = []
    for start in range(0, len(order), batch_size):
        rows = [ids[i] for i in order[start:start + batch_size]]
        sizes = [len(row) for row in rows]
        width = max(sizes)
        if runner.use_cuda_graphs:
            width += (-width) % 32
        x = torch.tensor([row + [0] * (width - len(row)) for row in rows],
                         device=runner.device, dtype=torch.long)
        lengths = torch.tensor(sizes, device=runner.device, dtype=torch.long)
        batches.append((x, lengths))
    return batches, np.argsort(order)


def measure(runner, prefixes, batch_size, sort=False):
    batches, restore = prepare(runner, prefixes, batch_size, sort)
    # Exercise every shape before timing, including all one-time captures.
    preds = torch.cat([runner.predict_ids(*b) for b in batches]).cpu().numpy()[restore]
    for i in range(40):
        runner.predict_ids(*batches[i % len(batches)])
    torch.cuda.synchronize(runner.device)
    if batch_size == 1:
        latency = []
        for _ in range(3):
            for x, lengths in batches:
                start = time.perf_counter_ns()
                runner.predict_ids(x, lengths)
                torch.cuda.synchronize(runner.device)
                latency.append((time.perf_counter_ns() - start) / 1e6)
        p50, p95 = np.percentile(latency, (50, 95))
        return preds, {"p50_ms": float(p50), "p95_ms": float(p95)}
    rates = []
    for _ in range(5):
        start = time.perf_counter_ns()
        for x, lengths in batches:
            runner.predict_ids(x, lengths)
        torch.cuda.synchronize(runner.device)
        rates.append(len(prefixes) * 1e9 / (time.perf_counter_ns() - start))
    return preds, {"median_flows_s": statistics.median(rates), "passes_flows_s": rates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path, help="Directory with best.pt and result.json")
    parser.add_argument("prefixes", type=Path, help="One hex prefix per line, up to four packets")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mode", choices=["lora", "merged", "graph"], default="graph",
                        help="Unmerged eager, merged eager, or merged CUDA Graph replay")
    args = parser.parse_args()
    prefixes = [bytes.fromhex(row) for row in args.prefixes.read_text().splitlines()]
    if len(prefixes) != 256 or not all(prefixes):
        parser.error("Supply exactly 256 nonempty hex prefixes")
    if torch.device(args.device).type != "cuda" or not torch.cuda.is_available():
        parser.error("This timing protocol requires a CUDA GPU")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.cuda.device(torch.device(args.device)):
        model, classes = load_classifier(args.adapter, args.device, merge_lora=args.mode != "lora")
        runner = ClassifierRunner(model, classes, use_cuda_graphs=args.mode == "graph")
        labels, original = measure(runner, prefixes, 32)
        reordered, sorted_result = measure(runner, prefixes, 32, sort=True)
        single, latency = measure(runner, prefixes, 1)
        print(json.dumps(dict(
            gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), mode=args.mode,
            precision="BF16 autocast, TF32 disabled", flows=len(prefixes),
            batch1=latency, batch32_original=original, batch32_sorted=sorted_result,
            label_changes_sorted=int(np.sum(reordered != labels)),
            label_changes_single=int(np.sum(single != labels)),
        ), indent=2))


if __name__ == "__main__":
    main()
