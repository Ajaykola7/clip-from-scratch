"""The figure in the README, from results/evaluation.json. The example pictures are drawn afresh; no weights needed.

    python3 scripts/plot.py        (after evaluate.py)
"""

import argparse
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from clip import data  # noqa: E402

BLUE, RED, GREY, GREEN, ORANGE = "#1a73e8", "#d93025", "#5f6368", "#188038", "#f29900"
NAMES = {"main": "Trained the usual way", "hard-negatives": "Also shown the\nswapped sentences", "small-batch": "Batches of 32,\nnot 256",
         "temperature-1": "Similarities\nnot sharpened"}


def examples(axis):
    """Six pictures and the sentences that go with them."""
    rng = np.random.default_rng(7)
    listed = [data.one(rng, data.SEEN), data.one(rng, data.SEEN)] + [data.two(rng, data.SEEN) for _ in range(4)]
    gap, size = 6, data.SIZE
    canvas = np.ones((2 * size + 3 * gap + 2 * 16, 3 * size + 4 * gap, 3))
    for index, things in enumerate(listed):
        row, col = divmod(index, 3)
        top, left = gap + row * (size + gap + 16), gap + col * (size + gap)
        canvas[top:top + size, left:left + size] = data.draw(things, rng)
        words = data.caption(things)
        if len(things) == 2:
            first, rest = words.split(" a ", 1)[0], words.split(" a ", 1)[1]
            words = f"{first}\na {rest}" if not words.startswith("a ") else "a " + words[2:].replace(" a ", "\na ", 1)
        axis.text(left + size / 2, top + size + 2, words, ha="center", va="top", fontsize=7.5)
    axis.imshow(canvas, interpolation="nearest")
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title("Pictures and their sentences")
    for side in axis.spines.values():
        side.set_visible(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results/evaluation.json")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/overview.png")
    arguments = parser.parse_args()
    if not arguments.results.exists():
        raise SystemExit(f"{arguments.results} is missing: run `python3 train.py --run main` and then `python3 evaluate.py` first")
    runs = json.loads(arguments.results.read_text())["runs"]
    order = [run for run in NAMES if run in runs]
    where = np.arange(len(order))
    figure, ((shown, naming), (apart, finding)) = plt.subplots(2, 2, figsize=(13, 9.2))
    examples(shown)

    naming.bar(where - 0.2, [100 * runs[r]["one_seen"]["right"] for r in order], 0.4, color=BLUE, label="combinations seen in training")
    naming.bar(where + 0.2, [100 * runs[r]["one_held_out"]["right"] for r in order], 0.4, color=ORANGE, label="combinations never seen")
    naming.axhline(100 / 30, color=GREY, lw=1, ls="--")
    naming.text(len(order) - 0.55, 100 / 30 + 2, "chance", fontsize=8.5, color=GREY, ha="right")
    naming.set_ylabel("one shape named rightly, out of 30 sentences (%)")
    naming.set_title("Naming a colour and shape it never saw together")
    naming.legend(frameon=False, fontsize=9, loc="center right")

    apart.bar(where - 0.2, [100 * runs[r]["two"]["colours_swapped"] for r in order], 0.4, color=BLUE, label="... the colours swapped")
    apart.bar(where + 0.2, [100 * runs[r]["two"]["relation_reversed"] for r in order], 0.4, color=GREEN, label="... the relation reversed")
    apart.axhline(50, color=GREY, lw=1, ls="--")
    apart.text(len(order) - 0.55, 52, "a coin toss", fontsize=8.5, color=GREY, ha="right")
    apart.set_ylabel("prefers the true sentence to the one with ... (%)")
    apart.set_title("Telling a sentence from the same words rearranged")
    apart.legend(frameon=False, fontsize=9, loc="upper right")

    finding.bar(where - 0.2, [100 * runs[r]["finding"]["first"] for r in order], 0.4, color=BLUE, label="first")
    finding.bar(where + 0.2, [100 * runs[r]["finding"]["in_first_five"] for r in order], 0.4, color="#a8c7fa", label="in the first five")
    finding.set_ylabel(f"a picture's own sentence, among {runs[order[0]]['finding']['sentences']:,} (%)")
    finding.set_title("Finding the sentence for a two-shape picture")
    finding.legend(frameon=False, fontsize=9, loc="upper right")

    for axis in (naming, apart, finding):
        axis.set_xticks(where)
        axis.set_xticklabels([NAMES[r] for r in order], fontsize=8.5)
        axis.set_ylim(0, 112)
        axis.set_yticks([0, 20, 40, 60, 80, 100])
        axis.grid(alpha=0.25, axis="y")
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=120, metadata={"Software": None})


if __name__ == "__main__":
    main()
