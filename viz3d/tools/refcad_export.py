"""Export the reference CAD models (your Super Heavy and Starship models, read through rocketcfd's
rocketcfd/refcad.py) to GLB files the 3-D viewer loads in place of its procedural vehicles.

  python viz3d/tools/refcad_export.py ../rocketcfd            -> viz3d/assets/ref/*.glb

Frames (the viewer's booster group: +X up the stack, 0 at the outer engine exits shifted by X0;
rudder fin on +Z): rocketcfd's booster body frame is the same up to that shift, so the booster is
written as is (x from the engine exits). The ship is written in the viewer's ship frame: x from the
aft end, the belly (heat shield) on +Z, the flaps at +/-Y. The grid fin is written in fin-local
coordinates (x along the body, y across, z out from the hull) for the viewer's fin pivots.

Colours are baked per vertex: brushed steel, the booster's engine section darker; the ship's
belly half and its flaps in black tiles. The files are generated from the models in rocketcfd's
cad/ folder and are not committed (see .gitignore): rerun this after pulling.
"""
import json
import os
import struct
import sys

import numpy as np


def write_glb(path, verts, faces, colors=None):
    """A single-mesh GLB: positions, smooth normals, optional RGBA8 vertex colours, uint32 indices."""
    import pyvista as pv
    m = pv.PolyData(np.asarray(verts, float), np.hstack([np.full((len(faces), 1), 3), faces]).ravel())
    if colors is not None:
        m.point_data["rgba"] = np.asarray(colors, np.uint8)
    # normals split at sharp edges (weld grooves, panel steps): averaged across them, the long thin
    # hull triangles shade in dark diagonal bands
    m = m.compute_normals(cell_normals=False, point_normals=True, split_vertices=True, feature_angle=30.0,
                          consistent_normals=True, auto_orient_normals=False)
    V = np.ascontiguousarray(m.points, np.float32)
    F = np.ascontiguousarray(np.asarray(m.faces).reshape(-1, 4)[:, 1:], np.uint32)
    N = np.ascontiguousarray(m.point_data["Normals"], np.float32)
    if colors is not None:
        colors = m.point_data["rgba"]
    blobs, views, accessors = [], [], []

    def add(arr, target, comp, ctype, count, typ, normalized=False, minmax=False):
        off = sum(len(b) for b in blobs)
        b = arr.tobytes()
        pad = (-len(b)) % 4
        blobs.append(b + b"\0" * pad)
        views.append(dict(buffer=0, byteOffset=off, byteLength=len(b), **({"target": target} if target else {})))
        acc = dict(bufferView=len(views) - 1, componentType=ctype, count=count, type=typ)
        if normalized:
            acc["normalized"] = True
        if minmax:
            acc["min"] = arr.min(0).tolist()
            acc["max"] = arr.max(0).tolist()
        accessors.append(acc)
        return len(accessors) - 1

    attrs = {"POSITION": add(V, 34962, 3, 5126, len(V), "VEC3", minmax=True),
             "NORMAL": add(N, 34962, 3, 5126, len(N), "VEC3")}
    if colors is not None:
        C = np.ascontiguousarray(colors, np.uint8)
        attrs["COLOR_0"] = add(C, 34962, 4, 5121, len(C), "VEC4", normalized=True)
    idx = add(F.ravel(), 34963, 1, 5125, F.size, "SCALAR")
    gltf = dict(asset=dict(version="2.0", generator="catchsim refcad_export"),
                scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)],
                meshes=[dict(primitives=[dict(attributes=attrs, indices=idx, mode=4)])],
                buffers=[dict(byteLength=sum(len(b) for b in blobs))], bufferViews=views, accessors=accessors)
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    bin_ = b"".join(blobs)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_)))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        fh.write(struct.pack("<II", len(bin_), 0x004E4942) + bin_)


def _tri(m):
    m = m.triangulate()
    return np.asarray(m.points, float), np.asarray(m.faces).reshape(-1, 4)[:, 1:]


def _decimate(m, target):
    m = m.triangulate().clean()
    if m.n_cells > target:
        m = m.decimate(1.0 - target / m.n_cells, volume_preservation=True)
    return m


def _steel(P, dark=None):
    x = P[:, 0]
    weld = np.exp(-((np.mod(x, 1.8) - 0.9) / 0.05) ** 2)
    base = 0.78 - 0.06 * weld
    rgb = np.stack([base * 0.98, base * 0.97, base * 0.95], -1)
    if dark is not None:
        rgb[dark] = 0.16
    return np.concatenate([(np.clip(rgb, 0, 1) * 255).astype(np.uint8), np.full((len(P), 1), 255, np.uint8)], 1)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    rc = os.path.abspath(argv[0] if argv else os.path.join(os.path.dirname(__file__), "..", "..", "..", "rocketcfd"))
    sys.path.insert(0, rc)
    from rocketcfd import refcad
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "ref")
    os.makedirs(out, exist_ok=True)
    b = refcad.booster_mesh()
    if b is None:
        raise SystemExit(f"no reference booster under {rc}/cad")
    b = _decimate(b, 450_000)
    P, F = _tri(b)
    r = np.hypot(P[:, 1], P[:, 2])
    dark = (P[:, 0] < 2.6) & (r > 4.4)                     # the engine-section band
    write_glb(os.path.join(out, "booster.glb"), P, F, _steel(P, dark))
    print(f"booster.glb: {len(F)} triangles")
    f = refcad.grid_fin_local()
    if f is not None:
        P, F = _tri(f.clean())
        # fin-local (a, t, zr) -> the viewer's fin frame (x = a, y = -t, z = zr), as rocketcfd's
        # fin_meshes places the rudder fin (body angle 90 deg: y = -t)
        Q = np.stack([P[:, 0], -P[:, 1], P[:, 2]], 1)
        write_glb(os.path.join(out, "gridfin.glb"), Q, F, _steel(Q))
        print(f"gridfin.glb: {len(F)} triangles; station x = {refcad.booster_fin_x():.3f} m")
        with open(os.path.join(out, "ref.json"), "w") as fh:
            json.dump(dict(fin_x=refcad.booster_fin_x(), booster_length=refcad.SH_LENGTH_M), fh)
    s = refcad.starship_mesh(0.0, verbose=True)
    if s is not None:
        s = _decimate(s, 350_000)
        P, F = _tri(s)
        # rocketcfd ship frame (belly -y, flaps +/-z) -> viewer (belly +Z, flaps +/-Y)
        Q = np.stack([P[:, 0], P[:, 2], -P[:, 1]], 1)
        r = np.hypot(P[:, 1], P[:, 2])
        tiles = (P[:, 1] < -0.15) | (r > 4.75)
        C = _steel(Q)
        C[tiles, :3] = 22
        write_glb(os.path.join(out, "ship.glb"), Q, F, C)
        print(f"ship.glb: {len(F)} triangles")


if __name__ == "__main__":
    main()
