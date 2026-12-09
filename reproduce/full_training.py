import json
import time

import numpy as np
import torch


def train_full(model, stage, lr, base, work, buckets, next_loss, save, save_json):
    final = work / (stage + ".pt")
    report = work / (stage + ".json")
    if report.exists():
        model.load_state_dict(torch.load(final, map_location="cuda", weights_only=True))
        return json.loads(report.read_text())
    manifest_path = base / (stage + ".manifest.json")
    while not manifest_path.exists():
        if (base / (stage + ".failed")).exists():
            raise RuntimeError("Cache preparation failed: " + stage)
        time.sleep(10)
    manifest = json.loads(manifest_path.read_text())
    raw = np.load(base / (stage + ".npy"), mmap_mode="c")
    lengths = np.load(base / (stage + "_lengths.npy")).astype(np.int32)
    with np.load(base / "baseline_inputs" / (stage + "_valid.npz")) as held:
        held_ids, held_data = held["ids"], held["tokens"]
    assert len(held_ids) == manifest["heldout_rows"]
    np.testing.assert_array_equal(raw[held_ids], held_data)
    lengths[held_ids] = 0
    eligible = np.flatnonzero(lengths > 1)
    assert len(eligible) == manifest["train_rows"]
    tokens = torch.as_tensor(raw, device="cuda")
    val_tokens = torch.as_tensor(held_data, device="cuda")
    val_lengths = np.count_nonzero(held_data, axis=1)
    val_batches = buckets(val_lengths, np.random.default_rng(0), 8192)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, fused=True)
    # Per-pass seeds make the permutation reproducible from any saved step.
    def plan(pass_index):
        batches = buckets(lengths, np.random.default_rng(42 + pass_index), 8192)
        order = np.concatenate(batches)
        assert len(order) == len(eligible)
        assert np.all(np.bincount(order, minlength=len(lengths)) == (lengths > 1))
        return batches

    batches = plan(0)
    steps_per_pass = len(batches)
    val_interval = 2_000
    patience = 5 * val_interval
    max_steps = 4 * steps_per_pass
    step = seen = best_step = 0
    history, history_steps = [], []
    best_loss = float("inf")
    recovery = work / (stage + ".resume.pt")
    if recovery.exists():
        state = torch.load(recovery, map_location="cuda", weights_only=True)
        assert state["source"] == manifest["source_sha256"] and state["max_steps"] == max_steps
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, seen = state["step"], state["seen"]
        best_step, best_loss, history = state["best_step"], state["best_loss"], state["history"]
        history_steps = state.get("history_steps", [(i + 1) * steps_per_pass for i in range(len(history))])
        assert len(history_steps) == len(history)
        del state
        if step >= steps_per_pass and step % steps_per_pass:
            batches = plan(step // steps_per_pass)
    config = dict(max_steps=max_steps, eval_steps=val_interval, patience_steps=patience, steps_per_pass=steps_per_pass,
                  train_rows=len(eligible), targets_per_pass=manifest["targets_per_pass"],
                  source_sha256=manifest["source_sha256"])
    print(stage, config, "starting at", step, flush=True)
    def status():
        save_json(dict(stage=stage, step=step, seen_targets=seen, best_step=best_step,
                       history=history, history_steps=history_steps, updated_unix=time.time(), **config), work / "progress.json")
    status()
    while step < max_steps and (not best_step or step-best_step < patience):
        if step and step % steps_per_pass == 0:
            batches = plan(step // steps_per_pass)
        rows = batches[step % steps_per_pass]
        model.train()
        loss = next_loss(model, tokens, lengths, rows)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        seen += int((lengths[rows] - 1).sum())
        step += 1
        if step % steps_per_pass == 0:
            assert seen == (step // steps_per_pass) * manifest["targets_per_pass"]
        evaluate = step % val_interval == 0 or step == max_steps
        if evaluate:
            model.eval()
            total, count = 0.0, 0
            with torch.inference_mode():
                for valid_rows in val_batches:
                    n = int((val_lengths[valid_rows]-1).sum())
                    total += n * next_loss(model, val_tokens, val_lengths, valid_rows).item()
                    count += n
            score = total/count
            assert np.isfinite(score)
            history.append(score)
            history_steps.append(step)
            print(stage, step, "held-out NLL", score, flush=True)
            if score < best_loss:
                best_step, best_loss = step, score
                save(model.state_dict(), work / f"{stage}.best{step}.pt")
        if step == 1 or step % 200 == 0 or evaluate:
            status()
        if step % 2000 == 0 or evaluate:
            save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step,
                      seen=seen, best_step=best_step, best_loss=best_loss, history=history, history_steps=history_steps,
                      max_steps=max_steps, source=manifest["source_sha256"]), recovery)
    assert best_step in history_steps and history_steps[-1] == step
    model.load_state_dict(torch.load(work / f"{stage}.best{best_step}.pt", weights_only=True))
    save(model.state_dict(), final)
    passes, tail = divmod(step, steps_per_pass)
    tail_targets = sum(int((lengths[rows] - 1).sum()) for rows in batches[:tail])
    assert seen == passes * manifest["targets_per_pass"] + tail_targets
    result = dict(**config, best_step=best_step, stop_step=step, heldout_nll=history,
                  history_steps=history_steps, seen_targets=seen, completed_passes=passes,
                  partial_pass_steps=tail, partial_pass_targets=tail_targets)
    save_json(result, report)
    return result
