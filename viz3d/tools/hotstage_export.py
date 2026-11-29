"""Hot-staging data for the 3-D video's prologue: the protection plates' gas temperature and
pressure against time from a rocketcfd hot-staging run (its hotstage.json), written to
viz3d/data/hotstage.json. The video then drives the hot-stage glow with the CFD history
(without the file it uses a start-up curve of the same shape).

  python viz3d/tools/hotstage_export.py ../rocketcfd/results/hot_staging_v4
"""
import json
import os
import sys


def main(folder, out=None):
    with open(os.path.join(folder, "hotstage.json")) as fh:
        hs = json.load(fh)
    hist = hs.get("history", hs if isinstance(hs, list) else [])
    t, T, p = [], [], []
    for r in hist:
        pl = r.get("plates") or {}
        if pl.get("T_max") is None:
            continue
        t.append(round(1e3 * float(r["t"]), 4))
        T.append(round(float(pl["T_max"]), 1))
        p.append(round(float(pl.get("p_max", 0.0)) / 1e3, 2))
    if len(t) < 2:
        raise SystemExit(f"{folder}: no plate history in hotstage.json")
    out = out or os.path.join(os.path.dirname(__file__), "..", "data", "hotstage.json")
    with open(out, "w") as fh:
        json.dump(dict(source=os.path.abspath(folder), t_ms=t, plates_T=T, plates_p_kPa=p), fh)
    print(f"wrote {out}: {len(t)} samples, {t[0]:.1f}-{t[-1]:.1f} ms, plates up to {max(T):.0f} K, {max(p):.0f} kPa")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
