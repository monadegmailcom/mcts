#!/usr/bin/env python3
"""Compares a cube-scramble run on Vertex with the reference run, snapshot by snapshot.

    python3 -I experiments/cube_compare.py seq234 sequence_moves=1

Fetches the run's records, benchmark results and new snapshots from the bucket into
checkpoints/, measures each snapshot with `bench_rubiks walks=` on the Mac (kept in
checkpoints/<run>.walks.txt) and prints, per hour of training, the run beside the reference
`scramble234` (docs/playbooks/cube-ladder-plan.md, sections 16 and 20): positions trained on,
losses on the same scrambles of single turns, and the wide beams' solves, solution lengths in
quarter turns, evaluations and seconds on the same cubes. The options after the run's name go to
bench_rubiks (the moves the network has).
"""
import glob
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "checkpoints")
BUCKET = "gs://rosi-487402-mcts/checkpoints"
BENCH = os.path.join(ROOT, "target/release/examples/bench_rubiks")
REFERENCE = "scramble234"
# The scrambles of the measure by cube size: as the runs train them.
WALKS = {3: "walks=2000 walk_depth=30 discount=0.9", 4: "walks=1000 walk_depth=50 discount=0.955"}
# The benchmark's files per snapshot and their steps, as docker/cube-scramble-bench names them.
ROWS = [
    ("c3", "beam:117", "3×3×3 width 117 by value"),
    ("c3", "beam:117:policy", "3×3×3 width 117 by policy"),
    ("c3", "beam:1024:policy", "3×3×3 width 1024 by policy"),
    ("c4_20", "beam:2048:policy", "4×4×4 20 turns, width 2048"),
    ("c4", "beam:4096:policy", "4×4×4 full, width 4096"),
    ("c4", "beam:1024:policy", "4×4×4 full, width 1024"),
    ("c4", "beam:256:policy", "4×4×4 full, width 256"),
]


def fetch(run):
    """The run's files from the bucket: records and results anew (the benchmark writes a
    snapshot's results step by step), snapshots once."""
    quiet = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for name in (f"{run}.iterations.jsonl", f"{run}.bench.log", f"{run}_epoch*.jsonl"):
        subprocess.run(["gcloud", "storage", "cp", f"{BUCKET}/{name}", DIR], **quiet)
    subprocess.run(["gcloud", "storage", "cp", "-n", f"{BUCKET}/{run}_epoch*.safetensors", DIR], **quiet)


def walks(run, snapshot, key, options):
    """The measure of `snapshot` on scrambles of single turns, by cube size: value error,
    share of last turns undone, cross-entropy among turns, share given to other moves."""
    path = os.path.join(DIR, f"{run}.walks.txt")
    lines = open(path).read().splitlines() if os.path.exists(path) else []
    env = dict(os.environ, LIBTORCH=f"{ROOT}/libtorch", LIBTORCH_BYPASS_VERSION_CHECK="1",
               DYLD_LIBRARY_PATH=f"{ROOT}/libtorch/lib", MCTS_CHECKPOINT_DIR=DIR)
    measured = {}
    for cube, scrambles in WALKS.items():
        line = next((l for l in lines if l.startswith(f"{key} cube{cube} ") and "|" in l), None)
        if line is None:
            command = [BENCH, f"cube={cube}", "slices=1", *options, f"model={snapshot}", *scrambles.split()]
            out = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600).stdout
            line = f"{key} cube{cube} " + next((l for l in out.splitlines() if l.strip().startswith("all")), "")
            with open(path, "a") as f:
                f.write(line + "\n")
        cells = [c.strip().rstrip("%") for c in line.split("|")[1:5]]
        if len(cells) == 4:
            measured[cube] = [float(c) for c in cells]
    return measured


def solves(prefix):
    """Per benchmark row of the snapshot `prefix`: solved, cubes, mean turns, evaluations per
    cube in thousands, seconds, and the share of the moves that were sequences."""
    found = {}
    for suffix, step, _ in ROWS:
        path = os.path.join(DIR, f"{prefix}_{suffix}.jsonl")
        if not os.path.exists(path):
            continue
        for record in map(json.loads, open(path)):
            # A run with sequences as moves ends its searches by the table of known commutators too.
            if record["step"] not in (step, step + ":endings"):
                continue
            stats = record["stats"]
            solved, cubes = stats["solved"][0], stats["reached"][0]
            moves = [mv for path in record.get("paths") or [] for mv in path or []]
            turns = 18 if suffix == "c3" else 24
            sequences = sum(mv >= turns for mv in moves) / len(moves) if moves else 0.0
            found[(suffix, step)] = (solved, cubes, stats["solve_moves"][0] / max(solved, 1),
                                     record["evaluations"] / cubes / 1e3, record["secs"], sequences)
    return found


def reference():
    """Per hour of the reference: positions in billions by cube size, snapshot name."""
    records = [json.loads(l) for l in open(os.path.join(DIR, f"{REFERENCE}.scrambles.jsonl"))]
    hours = {}
    for path in sorted(glob.glob(os.path.join(DIR, f"{REFERENCE}_m[0-9][0-9][0-9][0-9].safetensors"))):
        minutes = int(re.search(r"_m(\d+)\.", path).group(1))
        if minutes % 60:
            continue
        at = min(records, key=lambda r: abs(r["minutes"] - minutes))
        hours[minutes // 60] = ({s["cube"]: s["positions"] / 1e9 for s in at["sizes"]}, os.path.basename(path))
    return hours


def run_hours(run):
    """Per epoch of the run: positions in billions by cube size, snapshot name."""
    path = os.path.join(DIR, f"{run}.iterations.jsonl")
    if not os.path.exists(path):
        return {}
    hours, positions = {}, {}
    for record in map(json.loads, open(path)):
        own = record.get("scramble")
        if own:
            positions[record.get("cube", 4)] = positions.get(record.get("cube", 4), 0) + own["positions"]
        for practised in record.get("practice", []):
            if practised.get("scramble"):
                cube = practised["cube"]
                positions[cube] = positions.get(cube, 0) + practised["scramble"]["positions"]
        epoch = record.get("epoch")
        snapshot = f"{run}_epoch{epoch:03}.safetensors" if epoch else None
        if snapshot and os.path.exists(os.path.join(DIR, snapshot)):
            hours[epoch] = ({cube: n / 1e9 for cube, n in positions.items()}, snapshot)
    return hours


def main():
    run, options = sys.argv[1], sys.argv[2:]
    fetch(run)
    ours, theirs = run_hours(run), reference()
    if not ours:
        print(f"{run}: no snapshot with its records yet")
        return
    pair = lambda a, b, form: f"{form.format(a)} · {form.format(b)}" if b is not None else form.format(a)
    print(f"Each cell: {run} · {REFERENCE}\n")
    print("| Hour | Positions, billions | 3×3×3 cross-entropy among turns | 3×3×3 undoes the last turn "
          "| 3×3×3 value error² | 4×4×4 cross-entropy | 4×4×4 undoes | 4×4×4 value error² | Policy on sequences 3 / 4 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for hour, (positions, snapshot) in sorted(ours.items()):
        mine = walks(run, snapshot, f"e{hour:03}", options)
        ref = theirs.get(hour)
        other = walks(REFERENCE, ref[1], f"m{hour * 60:04}", []) if ref else {}
        cells = [str(hour), pair(sum(positions.values()), sum(ref[0].values()) if ref else None, "{:.2f}")]
        for cube in (3, 4):
            a, b = mine.get(cube), other.get(cube)
            if not a:
                cells += ["–"] * 3
                continue
            cells += [pair(a[2], b and b[2], "{:.3f}"), pair(a[1], b and b[1], "{:.1f}%"), pair(a[0], b and b[0], "{:.4f}")]
        cells.append(" / ".join(f"{mine[cube][3]:.0f}%" for cube in (3, 4) if cube in mine))
        print("| " + " | ".join(cells) + " |")
    print("\nSolved of the same cubes · mean solution in quarter turns · thousand evaluations per cube · seconds on the L4\n")
    print("| Hour | " + " | ".join(name for _, _, name in ROWS) + " | Moves that are sequences |")
    print("|---|" + "---|" * (len(ROWS) + 1))
    for hour, (_, snapshot) in sorted(ours.items()):
        mine = solves(snapshot.removesuffix(".safetensors"))
        ref = solves(theirs[hour][1].removesuffix(".safetensors")) if hour in theirs else {}
        if not mine:
            continue
        cells, shares = [str(hour)], []
        for suffix, step, _ in ROWS:
            a, b = mine.get((suffix, step)), ref.get((suffix, step))
            show = lambda r: f"{r[0]}/{r[1]} {r[2]:.1f}t {r[3]:.0f}k {r[4]:.0f}s" if r else "–"
            cells.append(f"{show(a)} · {show(b)}")
            if a:
                shares.append(f"{100 * a[5]:.0f}%")
        print("| " + " | ".join(cells) + " | " + " ".join(shares) + " |")


if __name__ == "__main__":
    main()
