"""Summarise the replay: how far each construction's price is from the trained one, and which
predicts results best. argv: replay dir, first date to score, fmt..."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

d_dir, since, fmts = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
rng = np.random.default_rng(7)
pd.set_option("display.width", 200)
ORDER = ["live", "live_bowlfix", "live_date", "date_bowlfix", "rebuilt", "train", "team"]


def boot(diff):
    i = rng.integers(0, len(diff), (4000, len(diff)))
    m = diff[i].mean(axis=1)
    return diff.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


for fmt in fmts:
    path = d_dir / f"replay_{fmt}.parquet"
    if not path.exists():
        continue
    full = pd.read_parquet(path)
    for label, d in (("all", full[full.date >= since]), ("eligible", full[(full.date >= since) & full.eligible])):
        if len(d) < 30:
            continue
        y = d.y.to_numpy()
        sq = {v: (d[f"p_{v}"].to_numpy() - y) ** 2 for v in ORDER}
        print(f"\n## {fmt} {label}: {len(d)} matches since {since}")
        print(f"{'construction':14}{'Brier':>8}{'minus live':>12}{'95% range':>22}{'price move v live: mean':>26}{'>3pt':>7}{'>5pt':>7}")
        for v in ORDER:
            m, lo, hi = boot(sq[v] - sq["live"])
            move = np.abs(d[f"p_{v}"] - d["p_live"]).to_numpy()
            tail = "" if v == "live" else f"{m:+12.4f}   [{lo:+.4f}, {hi:+.4f}]{100 * move.mean():18.1f}pt{np.mean(move > .03):7.0%}{np.mean(move > .05):7.0%}"
            print(f"{v:14}{sq[v].mean():8.4f}{tail}")
        gaps = {k: (d[f"live_{k}1"] - d[f"train_{k}1"]).abs().mean() for k in ("bat", "bowl")}
        signed = {k: (pd.concat([d[f"live_{k}{t}"] - d[f"train_{k}{t}"] for t in (1, 2)])).mean() for k in ("bat", "bowl")}
        for side in ("liveBat", "liveBowl"):
            mv = 100 * np.abs(d[f"p_{side}"] - d["p_train"]).mean()
            m, lo, hi = boot((d[f"p_{side}"].to_numpy() - y) ** 2 - sq["train"])
            print(f"  trained construction with only the {'batting' if side == 'liveBat' else 'bowling'} swapped for live: "
                  f"price moves {mv:.1f}pt, Brier {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
        print(f"  live minus trained squad rating: batting mean {signed['bat']:+.0f} (abs {gaps['bat']:.0f}), "
              f"bowling mean {signed['bowl']:+.0f} (abs {gaps['bowl']:.0f})")
