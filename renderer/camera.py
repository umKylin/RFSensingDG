import numpy as np
from PIL import Image


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def view(v, n, f, h=1200, angle=29):

    a = np.deg2rad(angle)
    el = np.deg2rad(6.0)
    cam = np.array([np.cos(a) * np.cos(el), np.sin(a) * np.cos(el), np.sin(el)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    up = np.cross(cam, right)
    R = np.stack([right, up, cam], 1).astype("f")
    p = (v - [0, 0, 0.876]) @ R
    p = p.astype("f")
    px = h / 1.88
    w = int(h * 0.644)
    xy = p[:, :2] * [px, -px] + [w * 0.50 - 0.5, h * 0.50 - 0.5]
    uv = xy[f].astype("f")
    left = np.maximum(np.ceil(uv.min(1)).astype("i"), 0)
    rgt = np.minimum(np.floor(uv.max(1)).astype("i"), [w - 1, h - 1])
    widths = np.maximum(rgt - left + 1, 0)
    area = widths[:, 0] * widths[:, 1]
    depth = np.full(w * h, -1.0e8, "f")
    faces = np.full(w * h, -1, "i")
    bar = np.zeros((w * h, 3), "f")
    # Depth test in triangle batches.
    for lo in range(0, len(f), 4000):
        fi = np.arange(lo, min(lo + 4000, len(f)))[area[lo : lo + 4000] > 0]
        if not len(fi):
            continue
        ix = np.repeat(fi, area[fi])
        off = np.arange(len(ix)) - np.repeat(np.cumsum(area[fi]) - area[fi], area[fi])
        xx = left[ix, 0] + off % widths[ix, 0]
        yy = left[ix, 1] + off // widths[ix, 0]
        u, vv, z = uv[ix].transpose(1, 2, 0)
        a, b = vv - u, z - u
        m = xx - u[0]
        q = yy - u[1]
        det = a[0] * b[1] - a[1] * b[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (m * b[1] - q * b[0]) / det
            t = (q * a[0] - m * a[1]) / det
        ok = (s >= -1e-5) & (t >= -1e-5) & (s + t <= 1.00001)
        if not np.any(ok):
            continue
        ids = ix[ok]
        ids2 = yy[ok] * w + xx[ok]
        bary = np.stack([1 - s[ok] - t[ok], s[ok], t[ok]], 1).astype("f")
        zz = np.sum(bary * p[f[ids], 2], 1)
        np.maximum.at(depth, ids2, zz)
        select = depth[ids2] == zz
        pix = ids2[select]
        bar[pix] = bary[select]
        faces[pix] = ids[select]
    mask = faces >= 0
    jj = f[faces[mask]]

    N = normalize(np.einsum("ik,ikd->id", bar[mask], n[jj])) @ R
    N[N[:, 2] < 0] *= -1

    dep = depth.reshape(h, w)
    occ = np.zeros(len(jj), "f")
    rr, cc = np.nonzero(mask.reshape(h, w))
    # Screen-space ambient occlusion.
    for k in [0.006, 0.018, 0.046, 0.093]:
        for x, y in [
            (1, 0),
            (0, 1),
            (-1, 0),
            (0, -1),
            (0.707, 0.707),
            (-0.707, 0.707),
            (-0.707, -0.707),
            (0.707, -0.707),
        ]:
            delta = (
                dep[
                    np.clip(rr - round(px * y * k), 0, h - 1),
                    np.clip(cc + round(px * x * k), 0, w - 1),
                ]
                - depth[mask]
            )
            agreement = (x * k * N[:, 0] + y * k * N[:, 1] + N[:, 2] * delta) / np.sqrt(
                k * k + delta * delta
            )
            occ += np.where(
                abs(delta) < 0.27,
                np.maximum(agreement - 0.07, 0) * np.exp(-np.abs(delta) / 0.14),
                0,
            )
    key = normalize(np.array([-0.60, 0.84, 0.68]))
    soft = np.maximum(0, N @ key)
    val = (0.675 + 0.31 * soft + 0.038 * N[:, 1] + 0.026 * N[:, 2]) * np.exp(-occ / 19)

    return {
        "idx": np.flatnonzero(mask),
        "size": (h, w),
        "light": val,
        "n": N,
        "visible": jj,
        "bary": bar[mask],
    }


def shade(g, colors):

    h, w = g["size"]
    raw = g["light"]
    brightness = np.clip(0.30 + 0.72 * raw, 0.48, 1.0)
    hot = colors * brightness[:, None]
    light = np.maximum(0.0, g["n"] @ normalize(np.array([-0.31, 0.34, 0.90])))[:, None]
    hot += 0.075 * light**15
    buf = np.full((w * h, 3), 255, "uint8")
    buf[g["idx"]] = np.clip(np.rint(hot * 255), 0, 255).astype("uint8")
    return Image.fromarray(buf.reshape(h, w, 3))
