"""What each trained model can and cannot tell apart.

    python3 evaluate.py

Reads weights/*.pt for the runs in train.py. Writes results/evaluation.json: naming a single shape from 30 candidate
sentences, for combinations seen in training and for the six that were held out; telling a two-thing picture's
sentence from the same sentence with the colours swapped and with the relation reversed; and finding a picture's
sentence among all the others. Everything is scored on the CPU.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import torch

from clip import data
from clip.model import load
from train import RUNS

ROOT = pathlib.Path(__file__).resolve().parent


@torch.no_grad()
def embed_pictures(model, pictures, rows=500):
    return torch.cat([model.embed_pictures(torch.from_numpy(pictures[i:i + rows])) for i in range(0, len(pictures), rows)]).numpy()


@torch.no_grad()
def embed_sentences(model, sentences, rows=1000):
    tokens = data.tokens(sentences)
    return torch.cat([model.embed_sentences(torch.from_numpy(tokens[i:i + rows])) for i in range(0, len(tokens), rows)]).numpy()


def test_sets(seed=1234):
    rng = np.random.default_rng(seed)
    seen = [data.one(rng, [pair]) for pair in data.SEEN for _ in range(50)]
    held = [data.one(rng, [pair]) for pair in data.HELD_OUT for _ in range(100)]
    pairs = [data.two(rng, data.SEEN) for _ in range(2000)]
    mixed = []
    while len(mixed) < 1000:                                          # two things, at least one of them a held-out combination
        things = data.two(rng, data.PAIRS)
        if any((t[0], t[1]) in data.HELD_OUT for t in things):
            mixed.append(things)
    return {name: (listed, data.pictures(listed, rng)) for name, listed in (("seen", seen), ("held", held), ("pairs", pairs), ("mixed", mixed))}


def naming(model, listed, pictures):
    """Choose among "a <colour> <shape>" for all 30 combinations."""
    choices = embed_sentences(model, [f"a {colour} {shape}" for colour, shape in data.PAIRS])
    picked = (embed_pictures(model, pictures) @ choices.T).argmax(1)
    truth = [(things[0][0], things[0][1]) for things in listed]
    guess = [data.PAIRS[index] for index in picked]
    return {"right": float(np.mean([g == t for g, t in zip(guess, truth)])), "colour_right": float(np.mean([g[0] == t[0] for g, t in zip(guess, truth)])),
            "shape_right": float(np.mean([g[1] == t[1] for g, t in zip(guess, truth)])),
            "guessed_a_held_out_combination": float(np.mean([g in data.HELD_OUT for g in guess]))}


def telling_apart(model, listed, pictures):
    """For two-thing pictures: is the true sentence closer than the one with colours swapped, or relation reversed?"""
    seen = embed_pictures(model, pictures)
    score = {name: (seen * embed_sentences(model, [make(things) for things in listed])).sum(1)
             for name, make in (("true", data.caption), ("colours", data.swapped_colours), ("relation", data.swapped_relation))}
    return {"colours_swapped": float((score["true"] > score["colours"]).mean()), "relation_reversed": float((score["true"] > score["relation"]).mean()),
            "both": float(((score["true"] > score["colours"]) & (score["true"] > score["relation"])).mean()),
            "mean_gap_colours": float((score["true"] - score["colours"]).mean()), "mean_gap_relation": float((score["true"] - score["relation"]).mean())}


def finding(model, listed, pictures):
    """Each picture's own sentence among every different sentence in the set, and each sentence's own picture."""
    sentences = [data.caption(things) for things in listed]
    different = sorted(set(sentences))
    own = np.array([different.index(sentence) for sentence in sentences])
    table = embed_pictures(model, pictures) @ embed_sentences(model, different).T
    rank = (table > table[np.arange(len(own)), own][:, None]).sum(1)
    back = table.argmax(0)                                            # the picture each sentence likes best
    return {"sentences": len(different), "first": float((rank == 0).mean()), "in_first_five": float((rank < 5).mean()),
            "picture_for_sentence": float(np.mean([sentences[back[i]] == different[i] for i in range(len(different))]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    if not any((ROOT / f"weights/{run}.pt").exists() for run in RUNS):
        raise SystemExit("no trained model in weights/: run `python3 train.py --run main` first")
    sets = test_sets()
    results = {"pictures": {name: len(listed) for name, (listed, _) in sets.items()}, "combinations": {"seen": len(data.SEEN), "held_out": len(data.HELD_OUT)},
               "runs": {}}
    for run in RUNS:
        path = ROOT / f"weights/{run}.pt"
        if not path.exists():
            continue
        model = load(path)[0]
        row = {"temperature": 1 / model.scale().item(), "one_seen": naming(model, *sets["seen"]), "one_held_out": naming(model, *sets["held"]),
               "two": telling_apart(model, *sets["pairs"]), "two_with_held_out": telling_apart(model, *sets["mixed"]), "finding": finding(model, *sets["pairs"])}
        results["runs"][run] = row
        print(f"{run}: names a seen combination {100 * row['one_seen']['right']:.1f}%, a held-out one {100 * row['one_held_out']['right']:.1f}%; "
              f"refuses swapped colours {100 * row['two']['colours_swapped']:.1f}%, reversed relation {100 * row['two']['relation_reversed']:.1f}%; "
              f"finds its sentence first {100 * row['finding']['first']:.1f}% of {row['finding']['sentences']}", flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/evaluation.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
