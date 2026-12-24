"""Watches a cube training run by its epochs (see docs/playbooks/cube-ladder-plan.md).

A run of `train_rubiks` with `epoch=<minutes>` ends every epoch with a snapshot, an evaluation and
a benchmark on fixed cubes. This script reads the run's records, prints one line per epoch, judges
the run by the plan's rules and appends its verdict to `<RUN>.watch.log`, one JSON line per epoch.

The yardstick is the benchmark: random cubes solved, summed over the benchmark's beam widths. As
long as a network solves fewer than 5% of them, the run is judged by its reach instead: the score
of the evaluation (`eval_beam=16` with a fixed `eval_seed`), the number of scramble depths it
solves in a row. Two measurements differ by more than noise when they are more than 1.5 standard
errors of their difference apart (the cubes are the same every time, so less than independent
samples would need).

The shares of the smaller cubes of a run (`mix`) follow their state. A size with a reference, the
random cubes a network trained on that size alone solves on the same benchmark, is learning until
it reaches it. Then it is kept: its share falls by a third at a time, down to a floor, as long as
it stays at the reference, and rises by half as soon as it is below it for two epochs. What a size
gives up or takes is shared by the sizes still learning and the run's own size.

Usage:
    python3 experiments/cube_watch.py RUN [--dir checkpoints] [--ssh root@HOST:PORT]
                                      [--remote /workspace/mcts/checkpoints]
                                      [--gate SOLVED] [--budget-hours H]
                                      [--mix 2:0.1,3:0.3] [--references 2:600,3:296]
                                      [--act [all|shares]]

- `--ssh`: the run is on a pod. Its records and epoch snapshots are copied to `--dir` first, and
  with `--act` the control file is copied back.
- `--gate`: the yardstick at which the run has reached its goal; `--budget-hours`: training time
  after which it stops.
- `--mix`: the shares the run started with (a `mix=` in the control file is the one in force);
  `--references`: per size the solved cubes of its benchmark it has to keep.
- `--act`: write the changes the watcher may make alone (learning rate, reuse, beam time, shares,
  stop) into `<RUN>.control`; `--act shares`: the shares only, e.g. while a change made by hand is
  being measured. What it may not write is only printed. Everything else is a proposal.

A fork test that was run is entered in `<RUN>.watch.log` by hand, as a line with its `epoch`, a
`verdict` and `"fork_test": true`: the watcher proposes one until then.

Meant to run once per epoch, e.g. from cron. An epoch that was judged before is not judged again.
"""
import argparse
import json
import math
import os
import subprocess
import time

WINDOW = 4  # epochs a stall is judged over
HOLD = 2  # epochs a change is held before the next one
EWA_GAIN = 0.003  # held-out loss the averaged weights must be better by to lower the learning rate
REACH_GAIN = 0.3  # rounds the self-play score must gain over the window to count as still rising
SHARE_FLOOR = 0.02  # the least share of a size that is kept: enough games to see it unlearn


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def noise(a, b, n):
    """What two counts `a` and `b` of `n` cubes must differ by to count as a change."""
    return 1.5 * math.sqrt(sum(x * (1 - x / n) for x in (a, b))) if n else 0.0


def solved(bench):
    return sum(bench["solved"]), bench["cubes"] * len(bench["widths"])


def beam_time(record):
    """Seconds of beam search in an iteration, of all the run's sizes together."""
    return sum((x.get("beam") or {}).get("secs", 0) for x in [record] + record.get("practice", []))


def epochs(records):
    """One summary per epoch: the iterations up to and including the one that ended it."""
    out, current = [], []
    for r in records:
        current.append(r)
        if r.get("epoch") is None or not r.get("bench"):
            continue
        last = current[-1]
        held = [x["held_out"] for x in current if x.get("held_out")]
        y, n = solved(last["bench"])
        out.append({
            "epoch": last["epoch"],
            "iteration": last["iteration"],
            "hours": last["train_secs"] / 3600,
            "yardstick": y,
            "cubes": n,
            "reach": (last.get("eval") or {}).get("score"),
            "reach_se": (last.get("eval") or {}).get("score_stderr"),
            "self_play": mean([x["self_play"]["score"] for x in current if x["self_play"]["games"]]),
            "loss": mean([x["policy_kl"] + x["value_loss"] for x in current]),
            "held_out": mean([h["policy_kl"] + h["value_loss"] for h in held]),
            "ewa_gain": mean([h["policy_kl"] + h["value_loss"] - h["ewa_policy_kl"] - h["ewa_value_loss"] for h in held]),
            "lr": last["learning_rate"],
            "reuse": mean([x.get("reuse", 0) for x in current]),
            "beam_time": mean([beam_time(x) for x in current]),
            "kept": {p["cube"]: solved(p["bench"]) for p in last.get("practice", []) if p.get("bench")},
        })
        current = []
    return out


def progress(a, b):
    """From epoch `a` to `b`: (gain, noise, description), by the yardstick once either solves 5% of
    the cubes, before that by the reach, or by the self-play score of a run without evaluations."""
    n = b["cubes"]
    if max(a["yardstick"], b["yardstick"]) >= 0.05 * n:
        return b["yardstick"] - a["yardstick"], noise(a["yardstick"], b["yardstick"], n), f"{a['yardstick']} -> {b['yardstick']} of {n} cubes"
    key, spread = ("reach", 1.5 * math.hypot(a["reach_se"], b["reach_se"])) if None not in (a["reach"], b["reach"]) else ("self_play", REACH_GAIN)
    return b[key] - a[key], spread, f"{key.replace('_', '-')} {a[key]:.1f} -> {b[key]:.1f}"


def table(es):
    sizes = sorted({size for e in es for size in e["kept"]})
    fmt = lambda x, f: "-" if x is None else format(x, f)
    print("epoch  hours   iter  yardstick   reach  self-play    loss  held-out  EWA gain       lr  reuse"
          + "".join(f"  kept {s}" for s in sizes))
    for e in es:
        print(f"{e['epoch']:5d} {e['hours']:6.2f} {e['iteration']:6d}  {e['yardstick']:4d}/{e['cubes']:<4d}  "
              f"{fmt(e['reach'], '6.2f')}  {fmt(e['self_play'], '9.2f')}  {fmt(e['loss'], '6.3f')}  "
              f"{fmt(e['held_out'], '8.4f')}  {fmt(e['ewa_gain'], '+8.4f')}  {e['lr']:7.5f}  {e['reuse']:5.1f}"
              + "".join(f"  {e['kept'][s][0]:4d}/{e['kept'][s][1]:<3d}" if s in e["kept"] else "       -" for s in sizes))


def parse_sizes(text, number=float):
    """`2:0.1,3:0.3` as {2: 0.1, 3: 0.3}."""
    return {int(size): number(value) for size, value in (part.split(":") for part in text.split(",") if part)}


def at_reference(e, size, reference):
    """Whether epoch `e` solved the size's reference, within the noise of the benchmark."""
    solved_now, cubes = e["kept"].get(size, (0, 0))
    return cubes > 0 and solved_now >= reference - noise(solved_now, reference, cubes)


def shares(es, log, mix, references):
    """The shares by the state of each size: (what the watcher sees, the new `mix` or None, whether
    it is a raise, which does not wait for other changes)."""
    last_mix = max((x["epoch"] for x in log if "mix" in x.get("change", {})), default=None)
    if last_mix is not None and es[-1]["epoch"] - last_mix < HOLD:
        return None, None, False
    new, notes, raised = dict(mix), [], False
    for size, reference in references.items():
        if size not in mix or len(es) < 2:
            continue
        name = f"{size}x{size}x{size}"
        kept = f"{es[-1]['kept'].get(size, (0, 0))[0]} of its reference {reference}"
        recent = [at_reference(e, size, reference) for e in es[-2:]]
        if all(recent) and mix[size] > SHARE_FLOOR:
            new[size] = max(SHARE_FLOOR, round(mix[size] * 2 / 3, 3))
            notes.append(f"the {name} holds {kept}: share {mix[size]:g} -> {new[size]:g}")
        elif not any(recent) and any(at_reference(e, size, reference) for e in es[:-2]):
            new[size] = round(mix[size] * 1.5, 3)
            notes.append(f"the {name} fell to {kept}, for two epochs: share {mix[size]:g} -> {new[size]:g}")
            raised = True
    if new == mix:
        return None, None, False
    # What the kept sizes give up or take goes to the sizes still learning, by their shares; the
    # run's own size, which has the rest of the mix, is one of them.
    learning = [size for size in mix if size not in references or not any(at_reference(e, size, references[size]) for e in es)]
    own = 1 - sum(mix.values())
    freed = sum(mix.values()) - sum(new.values())
    for size in learning:
        new[size] = round(mix[size] + freed * mix[size] / (own + sum(mix[x] for x in learning)), 3)
    if sum(new.values()) > 0.9:
        return "the shares leave the run's own size less than a tenth", None, False
    return "; ".join(notes), ",".join(f"{size}:{share:g}" for size, share in sorted(new.items())), raised


def judge(es, log, gate, budget_hours, references):
    """The verdict on the last epoch: (what the watcher sees, changes it may make alone, proposal)."""
    e = es[-1]
    y = e["yardstick"]
    # The shares are not among them: they have their own rule and hold (`shares`).
    changes = [x for x in log if x.get("change") and "mix" not in x["change"]]
    last_change = changes[-1] if changes else None
    since_change = e["epoch"] - last_change["epoch"] if last_change else None
    # One low epoch is within the yardstick's spread from epoch to epoch: a drop has to last two.
    best = max(es[:-2], key=lambda x: (x["yardstick"], x["reach"] or 0.0), default=None)
    drops = [progress(best, x) for x in es[-2:]] if best else []
    dropped = bool(drops) and all(lost < -spread for lost, spread, _ in drops)

    if not all(math.isfinite(x) for x in (e["loss"], e["held_out"] or 0.0)):
        return "losses are not numbers", None, "go back to the last good snapshot and undo the last change"
    if gate and y >= gate:
        if any(x.get("verdict", "").startswith("gate reached") for x in log):
            return "gate reached, final epoch done", {"stop": 1}, "tune the solver's beam (tune_beam)"
        return "gate reached", {"lr": e["lr"] / 10}, None
    if budget_hours and e["hours"] >= budget_hours:
        return f"budget of {budget_hours} h used up", {"stop": 1}, "write the verdict with the curves"
    if dropped:
        how = f"{drops[-1][2]}, for two epochs"
        if last_change and since_change <= HOLD:
            return f"dropped ({how}) after the change of epoch {last_change['epoch']}", last_change["undo"], None
        return f"dropped ({how})", None, f"go back to the snapshot of epoch {best['epoch']}"
    for size, (kept, cubes) in e["kept"].items():
        if size in references and any(at_reference(x, size, references[size]) for x in es):
            continue  # a size that reached its reference is kept there by its share (`shares`)
        was = max((x["kept"][size][0] for x in es[:-2] if size in x["kept"]), default=0)
        # Like a drop of the yardstick, it has to last two epochs.
        if all(size in x["kept"] and x["kept"][size][0] < was - noise(x["kept"][size][0], was, cubes) for x in es[-2:]):
            return f"the {size}x{size}x{size} lost strength ({was} -> {kept} of {cubes}, for two epochs)", None, "raise its share of the mix"
    if len(es) <= WINDOW:
        return "too early to judge", None, None
    before = es[-1 - WINDOW]
    gained, spread, how = progress(before, e)
    if gained > spread:
        return f"rising ({how})", None, None
    if since_change is not None and since_change < HOLD:
        return "stalled, holding the last change", None, None
    stall = f"stalled ({how} in {WINDOW} epochs)"
    if e["ewa_gain"] is not None and e["ewa_gain"] > EWA_GAIN:
        return stall + ", averaged weights are better", {"lr": e["lr"] / 3}, None
    gain = lambda key: e[key] - before[key] if None not in (e[key], before[key]) else 0.0
    if gain("self_play") > REACH_GAIN:
        # A fixed time for all sizes together, twice what the beam search has now (set, or taken
        # by `beam_ratio`).
        return stall + ", self-play still rising", {"beam_secs": max(10, round(2 * max(e["beam_secs"], e["beam_time"])))}, None
    if e["reuse"] > 1 and gain("held_out") > 0 > gain("loss"):
        return stall + ", held-out loss rising while the training loss falls", {"reuse": round(e["reuse"] * 2 / 3, 1)}, None
    if not any(x.get("fork_test") for x in log):
        return stall, None, "fork test over q_weight, reuse and beam share (tune_train) from the last snapshot"
    return stall + " after a fork test", None, "growth step: more mixtures, then width, then depth"


def read_control(path):
    """The settings of the control file at `path`."""
    if not os.path.exists(path):
        return {}
    return dict(word.split("=", 1) for line in open(path) for word in line.split("#")[0].split() if "=" in word)


def write_control(path, change, note):
    """Merges `change` into the control file at `path`, keeping its other settings."""
    settings = read_control(path)
    settings.update({k: v if isinstance(v, str) else f"{v:g}" for k, v in change.items()})
    with open(path, "w") as f:
        f.write(f"# {note}\n" + "".join(f"{k}={v}\n" for k, v in settings.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checkpoints"))
    ap.add_argument("--ssh", help="root@HOST:PORT of the pod the run is on")
    ap.add_argument("--remote", default="/workspace/mcts/checkpoints")
    ap.add_argument("--gate", type=int, default=0)
    ap.add_argument("--budget-hours", type=float, default=0)
    ap.add_argument("--mix", default="", help="the shares the run started with, as <size>:<share>,...")
    ap.add_argument("--references", default="", help="per size the solved cubes of its benchmark to keep, as <size>:<solved>,...")
    ap.add_argument("--act", nargs="?", const="all", choices=["all", "shares"])
    args = ap.parse_args()
    path = lambda suffix: os.path.join(args.dir, args.run + suffix)
    if args.ssh:
        host, port = args.ssh.rsplit(":", 1)
        ssh = f"ssh -o ConnectTimeout=20 -o BatchMode=yes -p {port}"
        os.makedirs(args.dir, exist_ok=True)
        # The pod's control file is the one in force: a copy of one that is gone there must not come back.
        if os.path.exists(path(".control")):
            os.remove(path(".control"))
        subprocess.run(["rsync", "-a", "-e", ssh, f"--include={args.run}.iterations.jsonl", f"--include={args.run}.control",
                        f"--include={args.run}_epoch*.safetensors", "--exclude=*", f"{host}:{args.remote}/", args.dir + "/"], check=True)

    es = epochs([json.loads(line) for line in open(path(".iterations.jsonl"))])
    if not es:
        print("no epoch has ended yet (train_rubiks needs epoch=<minutes>)")
        return
    table(es)
    log = [json.loads(line) for line in open(path(".watch.log"))] if os.path.exists(path(".watch.log")) else []
    judged = max((x for x in log if x["epoch"] >= es[-1]["epoch"]), key=lambda x: x["epoch"], default=None)
    if judged:
        print(f"\nepoch {es[-1]['epoch']} was judged before: {judged['verdict']}")
        return

    e = es[-1]
    control = read_control(path(".control"))
    # The settings in force, which an undo goes back to: the beam time (0: by `beam_ratio`) and the shares.
    e["beam_secs"] = float(control.get("beam_secs", 0))
    e["mix"] = control.get("mix", args.mix)
    references = parse_sizes(args.references, int)
    verdict, change, proposal = judge(es, log, args.gate, args.budget_hours, references)
    seen, mix, raised = shares(es, log, parse_sizes(e["mix"]), references)
    if seen:
        verdict += "; " + seen
    may_write = lambda c: args.act == "all" or (args.act == "shares" and "mix" in c)
    # One change at a time: a share that has to rise does not wait, one that may fall does.
    share_change = {"mix": mix} if mix else None
    changes = [c for c in ((share_change, change) if raised else (change, share_change)) if c]
    change = next((c for c in changes if may_write(c)), changes[0] if changes else None)
    entry = {"time": time.strftime("%F %T"), "epoch": e["epoch"], "hours": round(e["hours"], 2),
             "yardstick": e["yardstick"], "verdict": verdict}
    print(f"\nepoch {e['epoch']}: {verdict}")
    if change:
        text = " ".join(f"{k}={v}" if isinstance(v, str) else f"{k}={v:g}" for k, v in change.items())
        if may_write(change):
            write_control(path(".control"), change, f"cube_watch, epoch {e['epoch']}: {verdict}")
            if args.ssh:
                subprocess.run(["scp", "-q", "-o", "BatchMode=yes", "-P", port, path(".control"), f"{host}:{args.remote}/"], check=True)
            entry["change"] = change
            entry["undo"] = {k: e[k] for k in change if k in e}
            print(f"changed: {text}")
        else:
            entry["proposal"] = f"set {text}"
            print(f"would change (run with --act): {text}")
    if proposal:
        entry["proposal"] = "; ".join(filter(None, [entry.get("proposal"), proposal]))
        print(f"proposal for you: {proposal}")
    with open(path(".watch.log"), "a") as f:
        f.write(json.dumps(entry) + "\n")


if __name__ == "__main__":
    main()
