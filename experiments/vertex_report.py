#!/usr/bin/env python3
"""What a cube-scramble run on Vertex has written about itself, hour by hour, from the bucket alone.

    python3 experiments/vertex_report.py chosen234 [<folder>]

Needs gcloud and nothing else (no build, no GPU): for a machine that only watches. Fetches the
run's records and benchmark results (not the weights) into <folder> (default: ./vertex-report)
and prints, per epoch: the training losses the trainer recorded, and of the benchmark's fixed
cubes how many the wide beams solved, the mean solution in quarter turns, evaluations per cube,
seconds for all cubes, the share of the moves that were sequences, and in how many solutions a
sequence was the last move or came earlier. The same cubes in every run and every epoch
(docker/cube-scramble-bench), so rows of different runs compare.
"""
import glob
import json
import os
import re
import subprocess
import sys

BUCKET = "gs://rosi-487402-mcts/checkpoints"
# The benchmark's files per snapshot, their step, the cube's single turns, and a name.
ROWS = [
    ("c2", "beam:16", 6, "2×2×2 w16"),
    ("c3", "beam:117:policy", 18, "3×3×3 w117"),
    ("c3", "beam:1024:policy", 18, "3×3×3 w1024"),
    ("c4_20", "beam:2048:policy", 24, "4×4×4 20 turns w2048"),
    ("c4", "beam:4096:policy", 24, "4×4×4 full w4096"),
    ("c4", "beam:1024:policy", 24, "4×4×4 full w1024"),
    ("c4", "beam:256:policy", 24, "4×4×4 full w256"),
    ("c5", "beam:1024:policy", 30, "5×5×5 full w1024"),
    ("c5", "beam:256:policy", 30, "5×5×5 full w256"),
]


def fetch(run, folder):
    os.makedirs(folder, exist_ok=True)
    quiet = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for name in (f"{run}.iterations.jsonl", f"{run}.bench.log", f"{run}_epoch*.jsonl"):
        subprocess.run(["gcloud", "storage", "cp", f"{BUCKET}/{name}", folder], timeout=300, **quiet)


def training(run, folder):
    """Per epoch: training minutes, learning rate, positions per second, and per cube size the
    policy and value loss, each the mean over the epoch's iterations."""
    path = os.path.join(folder, f"{run}.iterations.jsonl")
    if not os.path.exists(path):
        return [], None
    records = [json.loads(line) for line in open(path)]
    rows, since = [], []
    for record in records:
        since.append(record)
        if record.get("epoch"):
            rows.append((record["epoch"], since))
            since = []
    return rows, (records[-1] if records else None)


def losses(records):
    """Mean policy and value loss by cube size, and positions per second of SGD."""
    sums, positions, seconds = {}, 0, 0.0
    for record in records:
        # The run's own cube is the largest: the next after the sizes it practises.
        practice = record.get("practice", [])
        parts = [(max([p["cube"] for p in practice], default=3) + 1, record.get("scramble"))]
        parts += [(p["cube"], p.get("scramble")) for p in practice]
        for cube, scramble in parts:
            if scramble:
                total = sums.setdefault(cube, [0.0, 0.0, 0])
                total[0] += scramble["policy_loss"]
                total[1] += scramble["value_loss"]
                total[2] += 1
                positions += scramble["positions"]
        seconds += record.get("sgd_secs", 0.0)
    means = {cube: (p / n, v / n) for cube, (p, v, n) in sums.items()}
    return means, positions / seconds if seconds else 0.0


def solves(run, folder, epoch):
    """Per benchmark row of the epoch: solved, cubes, mean turns, thousand evaluations per cube,
    seconds for all cubes, share of moves that are sequences, solutions ending in a sequence,
    solutions with one earlier."""
    found = {}
    for suffix, step, turns, name in ROWS:
        path = os.path.join(folder, f"{run}_epoch{epoch:03}_{suffix}.jsonl")
        if not os.path.exists(path):
            continue
        for record in map(json.loads, open(path)):
            # A run with sequences as moves ends its searches by the table of known commutators too.
            if record["step"] not in (step, step + ":endings"):
                continue
            stats = record["stats"]
            solved, cubes = stats["solved"][0], stats["reached"][0]
            paths = [p for p in record.get("paths") or [] if p]
            moves = [move for p in paths for move in p]
            share = sum(move >= turns for move in moves) / len(moves) if moves else 0.0
            last = sum(p[-1] >= turns for p in paths)
            earlier = sum(any(move >= turns for move in p[:-1]) for p in paths)
            found[name] = (solved, cubes, stats["solve_moves"][0] / max(solved, 1),
                           record["evaluations"] / cubes / 1e3, record["secs"], share, last, earlier)
    return found


def main():
    run = sys.argv[1]
    folder = sys.argv[2] if len(sys.argv) > 2 else "vertex-report"
    fetch(run, folder)
    epochs, newest = training(run, folder)
    if newest is None:
        print(f"{run}: no records in the bucket")
        return
    print(f"{run}: iteration {newest['iteration']}, {newest['train_secs'] / 60:.0f} training minutes, "
          f"learning rate {newest.get('learning_rate', 0):.2e}\n")
    print("Training loss, the mean of the hour's iterations: policy · value, by cube size\n")
    sizes = sorted({cube for _, records in epochs for cube in losses(records)[0]}) or [2, 3, 4]
    print("| Hour | Learning rate | Thousand positions per second | " + " | ".join(f"{c}×{c}×{c}" for c in sizes) + " |")
    print("|---|---|---|" + "---|" * len(sizes))
    for epoch, records in epochs:
        means, speed = losses(records)
        cells = [f"{means[c][0]:.3f} · {means[c][1]:.4f}" if c in means else "–" for c in sizes]
        print(f"| {epoch} | {records[-1].get('learning_rate', 0):.2e} | {speed / 1e3:.0f} | " + " | ".join(cells) + " |")
    found = [(epoch, g) for epoch, records in epochs for g in records[-1].get("growth", [])]
    if found:
        print("\nSequences the run looked for at each hour's end, on fresh full scrambles: searches that failed · "
              "searches a known commutator ended · the cube's sequences: % of the solutions' moves → % of the "
              "walks' steps from then on · the sequence the rule names, or else the one no move yet that the "
              "most solutions hold, with the solutions and the searches that hold it · what the rule did\n")
        print("| Hour | Cube | Width | Failed | Ended by the table | Sequences: used → trained | Sequence | Rule |")
        print("|---|---|---|---|---|---|---|---|")
        for epoch, g in found:
            probe, verdict = g["probe"], g["verdict"]
            added = verdict.get("Add") if isinstance(verdict, dict) else None
            new = [c for c in probe["candidates"] if not c["is_move"]]
            top = next((c for c in new if c["word"] == added), new[0] if new else None)
            top = (f"{top['word']} ({top['what']}): {top['solutions']['paths']} solutions, "
                   f"{top['searches']['paths']} searches") if top else "–"
            used = " ".join(f"{100 * taken / max(probe['solution_moves'], 1):.1f}" for taken in probe["taken"])
            trained = " ".join(f"{100 * share:.1f}" for share in g.get("shares", []))
            rule = verdict if isinstance(verdict, str) else " ".join(f"{k}: {v}" for k, v in verdict.items())
            print(f"| {epoch} | {g['cube']}×{g['cube']}×{g['cube']} | {g['width']} | {probe['failed']}/{probe['cubes']} | "
                  f"{probe['ended']} | {used + ' → ' + trained if used else '–'} | {top} | {rule} |")
    print("\nThe benchmark's fixed cubes: solved · mean solution in quarter turns · thousand evaluations per cube · "
          "seconds for all cubes · share of the moves that are sequences · solutions with a sequence as last move / earlier\n")
    print("| Hour | " + " | ".join(name for *_, name in ROWS) + " |")
    print("|---|" + "---|" * len(ROWS))
    done = sorted({int(m.group(1)) for p in glob.glob(os.path.join(folder, f"{run}_epoch*_c*.jsonl"))
                   if (m := re.search(r"_epoch(\d+)_", p))})
    for epoch in done:
        found = solves(run, folder, epoch)
        show = lambda r: (f"{r[0]}/{r[1]} · {r[2]:.1f} · {r[3]:.0f}k · {r[4]:.0f}s · {100 * r[5]:.0f}% · {r[6]} / {r[7]}"
                          if r else "–")
        print(f"| {epoch} | " + " | ".join(show(found.get(name)) for *_, name in ROWS) + " |")


if __name__ == "__main__":
    main()
