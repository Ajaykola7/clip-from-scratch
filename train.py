"""Train the picture and sentence encoders.

    python3 train.py --run main        # or hard-negatives, small-batch, temperature-1

Nothing to download: pictures and sentences are made as training goes. Writes weights/<run>.pt and
results/training_<run>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time

import numpy as np
import torch

from clip import data
from clip.model import Clip, save

ROOT = pathlib.Path(__file__).resolve().parent
RUNS = {
    "main": {},
    "hard-negatives": {"hard": True},                                   # each two-thing picture also refuses its sentence with the colours, or the relation, swapped
    "small-batch": {"rows": 32},                                        # 31 wrong sentences to refuse in place of 255
    "temperature-1": {"temperature": 1.0, "learn_temperature": False},  # similarities compared as they are, not sharpened
}


def pick_device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def batch(rows, rng, hard=False, share_of_two=0.5):
    """Pictures, their sentences as tokens, and (if `hard`) the swapped sentences of the two-thing pictures."""
    listed = data.scenes(rows, rng, share_of_two)
    extra = None
    if hard:
        wrong = [swap(things) for things in listed if len(things) == 2 for swap in (data.swapped_colours, data.swapped_relation)]
        extra = data.tokens(wrong) if wrong else None
    return data.pictures(listed, rng), data.tokens([data.caption(things) for things in listed]), extra


def fit(model, steps, rows, device, rng, hard=False, peak=1e-3, report=None, every=500):
    optimiser = torch.optim.AdamW(model.parameters(), peak, weight_decay=0.01)
    history = []
    for step in range(steps):
        for group in optimiser.param_groups:
            group["lr"] = peak * min(1.0, (step + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        pictures, tokens, extra = batch(rows, rng, hard)
        model.train()
        loss = model.loss(torch.from_numpy(pictures).to(device), torch.from_numpy(tokens).to(device),
                          None if extra is None else torch.from_numpy(extra).to(device))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        if (step + 1) % every == 0 or step + 1 == steps:
            row = {"step": step + 1, "loss": loss.item(), "temperature": 1 / model.scale().item()}
            history.append(row)
            if report:
                print("  ".join(f"{k} {v:.4g}" for k, v in row.items()), flush=True)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", choices=RUNS, default="main")
    parser.add_argument("--steps", type=int, default=4000)
    arguments = parser.parse_args()
    settings = {"hard": False, "rows": 256, "temperature": 0.07, "learn_temperature": True, **RUNS[arguments.run]}
    device = pick_device()
    torch.manual_seed(0)
    model = Clip(settings["temperature"], settings["learn_temperature"]).to(device)
    begin = time.time()
    history = fit(model, arguments.steps, settings["rows"], device, np.random.default_rng(0), settings["hard"], report=True)
    for folder in ("weights", "results"):
        (ROOT / folder).mkdir(exist_ok=True)
    save(model.cpu(), ROOT / f"weights/{arguments.run}.pt", run=arguments.run)
    record = {"run": arguments.run, "settings": settings, "steps": arguments.steps, "parameters": sum(p.numel() for p in model.parameters()),
              "minutes": (time.time() - begin) / 60, "history": history}
    (ROOT / f"results/training_{arguments.run}.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
