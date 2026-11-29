"""Hot-staging data for the 3-D video's prologue: the protection plates' gas temperature and
pressure against time from a rocketcfd hot-staging run (its hotstage.json), written to
viz3d/data/hotstage.json. The video then drives the hot-stage glow with the CFD history
(without the file it uses a start-up curve of the same shape).

  python viz3d/tools/hotstage_export.py ../rocketcfd/results/hot_staging_v4
  python viz3d/tools/hotstage_export.py ../rocketcfd/results/hot_staging_v4 --separation ../rocketcfd/results/separation
"""
import json
import os
import sys


def separation_curve(sep_folder):
    """(t [s], gap [m]) of a rocketcfd separation ladder (cases/hot_staging_separation.py), from its
    gap runs' forces, integrated as that script does."""
    import importlib.util
    here = os.path.dirname(os.path.abspath(__file__))
    cand = [os.path.join(sep_folder, "..", "..", "cases", "hot_staging_separation.py"),
            os.path.join(here, "..", "..", "..", "rocketcfd", "cases", "hot_staging_separation.py")]
    path = next((c for c in cand if os.path.exists(c)), None)
    if path is None:
        raise SystemExit("cannot find rocketcfd/cases/hot_staging_separation.py next to the separation folder")
    spec = importlib.util.spec_from_file_location("hss", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    with open(os.path.join(sep_folder, "separation.json")) as fh:
        sj = json.load(fh)
    F = m.gap_forces(sep_folder)
    tr = m.integrate(F, sj["m_ship_t"] * 1e3, sj["m_booster_t"] * 1e3, sj["ship_thrust_MN"] * 1e6,
                     sj["booster_thrust_MN"] * 1e6, t_max=6.0, dt=0.01)
    return [round(float(v), 3) for v in tr[:, 0]], [round(float(v), 3) for v in tr[:, 1]]


def main(folder, out=None, separation=None):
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
    data = dict(source=os.path.abspath(folder), t_ms=t, plates_T=T, plates_p_kPa=p)
    if separation:
        data["sep_t"], data["sep_gap"] = separation_curve(separation)
        print(f"separation from {separation}: gap {data['sep_gap'][-1]:.0f} m after {data['sep_t'][-1]:.0f} s")
    with open(out, "w") as fh:
        json.dump(data, fh)
    print(f"wrote {out}: {len(t)} samples, {t[0]:.1f}-{t[-1]:.1f} ms, plates up to {max(T):.0f} K, {max(p):.0f} kPa")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="a rocketcfd hot-staging run (its hotstage.json)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--separation", default=None,
                    help="a rocketcfd separation ladder folder: the prologue's ship then follows its gap(t)")
    a = ap.parse_args()
    main(a.folder, a.out, a.separation)
