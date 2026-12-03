"""Cache-budget sweep: one run per `--num-blocks` value, plus a table.

`python -m v1sim.sweep --task-config PATH --num-blocks 74 100 ... --out DIR`
writes `DIR/<blocks>/` (a full run directory each), `DIR/sweep.csv` and
`DIR/sweep.md`.
"""

import argparse
import csv
from pathlib import Path

from v1sim.run import config_from_args, parse_args, run

COLUMNS = [
    ("blocks", "{}"),
    ("requests", "{}"),
    ("hit_rate", "{:.4f}"),
    ("cached_tokens", "{}"),
    ("prompt_tokens", "{}"),
    ("evictions", "{}"),
    ("preempted", "{}"),
    ("qttft_mean_s", "{:.4f}"),
    ("qttft_p99_s", "{:.4f}"),
    ("virtual_time_s", "{:.2f}"),
    ("steps", "{}"),
]


def row(blocks: int, summary: dict) -> dict:
    g = summary["global"]
    return {
        "blocks": blocks,
        "requests": g["num_requests"],
        "hit_rate": g["hit_rate"],
        "cached_tokens": g["cached_tokens"],
        "prompt_tokens": g["prompt_tokens"],
        "evictions": summary["num_evictions"],
        "preempted": summary["num_preempted_requests"],
        "qttft_mean_s": summary["qttft"]["mean"],
        "qttft_p99_s": summary["qttft"]["p99"],
        "virtual_time_s": summary["final_virtual_time"],
        "steps": summary["num_steps"],
    }


def markdown(rows: list[dict]) -> str:
    names = [c for c, _ in COLUMNS]
    lines = ["| " + " | ".join(names) + " |", "|" + "---|" * len(names)]
    for r in rows:
        cells = [fmt.format(r[c]) for c, fmt in COLUMNS]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m v1sim.sweep", add_help=False)
    p.add_argument("--num-blocks", type=int, nargs="+", required=True)
    p.add_argument("--out", required=True)
    own, rest = p.parse_known_args(argv)
    out = Path(own.out)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for blocks in own.num_blocks:
        args = parse_args(rest + ["--num-blocks", str(blocks)])
        summary, _ = run(config_from_args(args), out / str(blocks))
        rows.append(row(blocks, summary))
        print(markdown(rows[-1:]).splitlines()[-1], flush=True)
    with open(out / "sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[c for c, _ in COLUMNS])
        w.writeheader()
        w.writerows(rows)
    table = markdown(rows)
    (out / "sweep.md").write_text(table)
    print("\n" + table)


if __name__ == "__main__":
    main()
