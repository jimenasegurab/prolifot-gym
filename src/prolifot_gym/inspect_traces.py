"""Read agent traces episode by episode.

    python -m prolifot_gym.inspect_traces results/traces.jsonl            # one line per episode
    python -m prolifot_gym.inspect_traces results/traces.jsonl --seed 7   # full trace of one episode
    python -m prolifot_gym.inspect_traces results/traces.jsonl --worst 5  # the five lowest-reward episodes

Each episode line shows the tools called, the submission against the truth, the
reward terms and the failure labels from evaluate.failure_labels.
"""
from __future__ import annotations

import argparse
import json

from .evaluate import failure_labels


def line(rec) -> str:
    r = rec["result"]
    calls = [e["name"] + (f"({e['args'].get('model')})" if e["name"] == "run_model" else "")
             for e in rec["trace"] if e["type"] == "tool"]
    sub, t = rec["submission"] or {}, rec["truth"]
    s = (f"seed {rec['seed']:4d} {rec['regime']:13s} reward {r['reward']:.3f}  "
         f"pred {sub.get('median', float('nan')):.2f} [{sub.get('lo', float('nan')):.2f}, {sub.get('hi', float('nan')):.2f}] "
         f"vs {t['N_final']:.2f}  stall {sub.get('stall_day')} vs {t['stall_day']}  ")
    return s + f"labels {failure_labels(rec) or ['ok']}  calls {' > '.join(calls)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--worst", type=int)
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.traces)]
    if a.seed is not None:
        rec = next(r for r in recs if r["seed"] == a.seed)
        print(line(rec), "\n")
        for e in rec["trace"]:
            print(json.dumps(e, indent=1)[:2000])
        return
    if a.worst:
        recs = sorted(recs, key=lambda r: r["result"]["reward"])[: a.worst]
    for r in recs:
        print(line(r))


if __name__ == "__main__":
    main()
