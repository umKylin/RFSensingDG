from pathlib import Path

import numpy as np

from .camera import shade, view

ROOT = Path(__file__).resolve().parents[1]
IDS = ("C0", "C5")
TIMES = np.arange(-8, 9, 2) / 10.0


def project(vertices, d, pos, values):

    x, y, z = vertices.astype(np.float32).T
    fraction = 0.5 * (1 + d * x[:, None])
    row = (1 - fraction) * (1.593 - 0.30 * np.arange(6, dtype="f")[None, :]) + fraction * 1.23
    col = (1 - fraction) * (-0.75 + 0.30 * np.arange(6, dtype="f")[None, :])
    wz = np.exp(-0.5 * ((row - z[:, None]) / 0.135) ** 2)
    out = np.zeros((len(vertices), len(values)), np.float32)
    for shift in [-0.10, -0.05, 0, 0.05, 0.10]:
        wy = np.exp(-0.5 * ((col - d * (y[:, None] + pos + shift)) / 0.135) ** 2)
        mat = (wz[:, :, None] * wy[:, None, :]).reshape(len(vertices), 36)
        mat /= mat.sum(1, keepdims=True) + 0.28
        out += 0.2 * (mat @ values.T.astype("f"))
    return out


PALETTE = [
    ["#FCFCFA", "#66E1F9", "#00A5F2", "#0060D5", "#0039A7", "#102689", "#080F51"],
    ["#FCFCFA", "#FFC438", "#FF8200", "#FA4500", "#D20F00", "#9D0008", "#670011"],
    ["#FCFCFA", "#D3D7DB", "#A9B0B8", "#788490", "#525A64", "#303742", "#171C25"],
]
KNOTS = np.array([0, 0.06, 0.14, 0.26, 0.46, 0.72, 1.0])


def ramp_values(x, index):
    pal = np.array([[int(h[k : k + 2], 16) for k in (1, 3, 5)] for h in PALETTE[index]]) / 255.0
    return np.stack([np.interp(x, KNOTS, channel) for channel in pal.T], -1)


def colors(values, limit):
    order = np.sort(values, axis=-1)
    gap = (order[..., -1] - order[..., -2]) / limit
    if not np.isfinite(gap).all():
        raise ValueError("Invalid local contribution")
    gap = np.minimum(gap, 1.0)
    group = values.argmax(-1)
    out = np.empty(values.shape)
    for i in range(3):
        mask = group == i
        out[mask] = ramp_values(gap[mask], i)
    return out


def read_fields():

    # Direction, condition, link, time, evidence channel.
    data = []
    for label in IDS:
        with np.load(ROOT / "data" / f"{label}.npz", allow_pickle=False) as z:
            v = z["evidence"]
        if v.shape != (2, 3, 36, 9, 3) or not np.isfinite(v).all():
            raise ValueError(f"Unexpected evidence array in {label}")
        if np.max(np.abs(v.sum(-1))) > 1e-7:
            raise ValueError(f"Uncentered evidence in {label}")
        data.append(v)
    return np.stack(data, axis=2)


def vertex_fields(fields, vertices, offsets):

    results = []
    for j, (vert, offset) in enumerate(zip(vertices, offsets)):
        layers = []
        for index, direction in enumerate((-1, 1)):
            values = fields[index, :, :, :, j, :].transpose(0, 1, 3, 2).reshape(-1, 36)
            layers.append(project(vert, direction, offset, values))
        results.append((layers[0] + layers[1]).reshape(-1, 3, 2, 3))
    return np.stack(results)


def render():

    with np.load(Path(__file__).with_name("walker.npz"), allow_pickle=False) as mesh:
        vertices = mesh["vertices"]
        normals = mesh["normals"]
        faces = mesh["triangles"]
        fields = vertex_fields(read_fields(), vertices, mesh["offsets"])
    # One scale for every frame and condition.
    ordered = np.sort(fields, axis=-1)
    limit = float(np.max(ordered[..., 2] - ordered[..., 1]))
    if not 0 < limit < np.inf:
        raise ValueError("Invalid shared color range")
    for j in range(len(TIMES)):
        with np.errstate(invalid="ignore", divide="ignore"):
            cam = view(vertices[j], normals[j], faces)
        for method in range(3):
            for person in range(len(IDS)):
                frame = fields[j, :, method, person]
                sampled = np.einsum("ij,ijc->ic", cam["bary"], frame[cam["visible"]])
                rgb = colors(sampled, limit)
                yield (method, person, j), shade(cam, rgb)
