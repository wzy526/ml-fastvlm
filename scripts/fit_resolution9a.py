"""E9A. Fit probes after multi-GPU extraction. Only train and validation labels enter fitting."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch

from scripts.resolution9a import (
    ALPHAS,
    CAP,
    DENSE_LAYER,
    SEED,
    VECTORS,
    check_isolation,
    resolve_aliases,
    separated,
    split_summary,
    validate_layout,
)


def load_run(root, mode):
    world = int((root / "world").read_text())
    shards = [root / f"rank-{r}.pt" for r in range(world)]
    if not shards or set(shards) != set(root.glob("rank-*.pt")):
        raise ValueError("Incomplete E9A shards")
    rows, meta = [], None
    for rank, path in enumerate(shards):
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if meta is None:
            meta = data["meta"]
        if (
            data["rank"] != rank
            or data["meta"] != meta
            or meta["mode"] != mode
            or meta["world"] != world
            or meta["cap"] != CAP
            or meta["seed"] != SEED
            or [r["index"] for r in data["rows"]] != list(range(rank, meta["n"], world))
        ):
            raise ValueError(f"Inconsistent or incomplete shard {rank}")
        rows.extend(data["rows"])
    rows.sort(key=lambda r: r["index"])
    manifest = [{k: r[k] for k in ("image", "q", "box", "source", "split")} for r in rows]
    if hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() != meta["manifest"]:
        raise ValueError("Row manifest mismatch")
    validate_layout(rows, mode, meta["n"])
    pairs = [r for r in rows if r["split"] == "pair"]
    for a, b in zip(pairs[::2], pairs[1::2]):
        if a["image"] != b["image"] or not separated(a, b):
            raise ValueError("Invalid natural question pair")
    seen = {}
    shape = rows[0]["features"].shape
    for r in rows:
        if seen.setdefault(r["image"], r["digest"]) != r["digest"]:
            raise ValueError(f"Image contents changed during extraction: {r['image']}")
        h, w, d = r["grid"].shape
        if (
            r["features"].shape != shape
            or shape[0] != len(VECTORS)
            or shape[1] < DENSE_LAYER
            or shape[2] != d
            or not 0 < h * w <= CAP
            or not len(r["words"])
            or r["words"].shape[1] != d
        ):
            raise ValueError(f"Invalid feature size at row {r['index']}")
    kept, excluded = resolve_aliases(rows)
    return dict(meta, excluded=excluded), kept


def ridge(x, y, alpha):
    """Fit standardized features and an unpenalized intercept on the first len(y) rows."""
    n = len(y)
    mu = y.mean(0)
    z = (x - x[:n].mean(0)) / x[:n].std(0, unbiased=False).clamp_min(1e-6)
    train = z[:n]
    dual = n < x.shape[1]
    gram = train @ train.T if dual else train.T @ train
    gram.diagonal().add_(alpha * n)
    rhs = y - mu if dual else train.T @ (y - mu)
    weights = torch.cholesky_solve(rhs, torch.linalg.cholesky(gram))
    if dual:
        weights = train.T @ weights
    return (mu + z[n:] @ weights).clamp(0, 1)


def error(pred, target):
    return torch.linalg.vector_norm(pred - target, dim=-1).mean().item()


def fit_linear(features, train, val):
    predictions, selected, curve = {}, {}, []
    for j, name in enumerate(VECTORS):
        best = float("inf")
        for layer in range(features.shape[2]):
            x = features[:, j, layer].to(device=train.device, dtype=torch.float32)
            for alpha in ALPHAS:
                pred = ridge(x, train, alpha)
                score = error(pred[: len(val)], val)
                config = {"arm": name, "state": layer + 1, "alpha": alpha, "val_error": score}
                curve.append(config)
                if score < best:
                    selected[name], best = config, score
                    predictions[name] = pred[len(val) :].cpu().tolist()
        print("validation", selected[name], flush=True)
    return predictions, selected, curve


def fit_dense(rows, train, val, epochs):
    """Small Where Head trained from scratch on the same centres, using the full state-8 grid."""
    from llava.model.where_dat import _WhereXAttnHead

    torch.manual_seed(SEED)
    n, v = len(train), len(val)
    device = train.device
    d = rows[0]["grid"].shape[-1]
    head = _WhereXAttnHead(d, d, d=128, layers=2, heads=4).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4)
    # Grids are cached after the backbone has exited. Store only one state per image on device.
    grids = [(r["grid"].to(device), r["words"].to(device)) for r in rows]
    positions = {}
    for grid, _ in grids:
        h, w = grid.shape[:2]
        if (h, w) not in positions:
            y, x = torch.meshgrid(
                torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
            )
            positions[h, w] = torch.stack(((x + 0.5) / w, (y + 0.5) / h), -1)
    targets = []
    for i, (grid, _) in enumerate(grids[:n]):
        h, w = grid.shape[:2]
        # Bilinear weights on cell centres. Supervision contains no box size.
        dx, dy = (positions[h, w] - train[i]).abs().unbind(-1)
        mass = (1 - dx * w).clamp_min(0) * (1 - dy * h).clamp_min(0)
        targets.append(mass.flatten() / mass.sum())

    @torch.no_grad()
    def predict(items):
        head.eval()
        preds = []
        for grid, words in items:
            p = head(grid, words).flatten().softmax(0)
            xy = positions[grid.shape[:2]].reshape(-1, 2)
            preds.append(torch.stack([p @ xy, xy[p.argmax()]]))
        return torch.stack(preds)

    best, curve = float("inf"), []
    for epoch in range(1, epochs + 1):
        head.train()
        order = torch.randperm(n).tolist()
        for start in range(0, n, 8):
            batch = order[start : start + 8]
            optimizer.zero_grad(set_to_none=True)
            for i in batch:
                logp = head(*grids[i]).flatten().log_softmax(0)
                (-(targets[i] * logp).sum() / len(batch)).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        pred = predict(grids[n : n + v])
        for k, method in enumerate(("expectation", "peak")):
            score = error(pred[:, k], val)
            config = {
                "arm": "D1",
                "state": DENSE_LAYER,
                "epoch": epoch,
                "readout": method,
                "val_error": score,
            }
            curve.append(config)
            if score < best:
                best, chosen, best_k = score, config, k
                weights = copy.deepcopy(head.state_dict())
        print("validation", curve[-2:], flush=True)
    head.load_state_dict(weights)
    return predict(grids[n + v :])[:, best_k].cpu().tolist(), chosen, curve


def fit(meta, rows, device):
    check_isolation(rows)
    # Extraction targets can exceed the retained counts. Never slice into held-out labels.
    n = sum(r["split"] == "train" for r in rows)
    v = sum(r["split"] == "val" for r in rows)
    boxes = torch.tensor([r["box"] for r in rows[: n + v]], device=device, dtype=torch.float32)
    train, val = ((boxes[:, :2] + boxes[:, 2:]) / 2).split([n, v])
    features = torch.stack([r.pop("features") for r in rows])
    state_count = features.shape[2]
    predictions, selected, curve = fit_linear(features, train, val)
    del features
    dense, selected["D1"], history = fit_dense(rows, train, val, 1 if meta["mode"] == "smoke" else 4)
    predictions.update(D1=dense, C0=[[0.5, 0.5]] * len(dense), C3=[train.mean(0).tolist()] * len(dense))

    # Lock both choices before reading the held-out targets.
    def choose(arms):
        return min(arms, key=lambda a: selected[a]["val_error"])

    choices = {"single": choose(["A1", "A2"]), "text": choose(["C1q", "C1a", "C1m"])}
    records = []
    for i, r in enumerate(rows):
        record = {
            k: r[k]
            for k in ("index", "source", "split", "digest", "question_last_id", "assistant_last_id")
        }
        record["grid_hw"] = list(r["grid"].shape[:2])
        if i >= n + v:
            record.update(box=r["box"], xy={arm: pred[i - n - v] for arm, pred in predictions.items()})
        records.append(record)
    return {
        "meta": dict(meta, layers=state_count),
        "selected": selected,
        "choices": choices,
        "validation": curve + history,
        "rows": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    args = parser.parse_args()
    mode = (args.run / "mode").read_text().strip()
    meta, rows = load_run(args.run, mode)
    print(split_summary(meta, rows), flush=True)
    result = fit(meta, rows, torch.device(args.device))
    result["meta"]["fit_device"] = args.device
    (args.run / "results.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
