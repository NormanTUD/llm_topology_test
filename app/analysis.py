"""Offline/live introspection of a trained Topo Lab network.

The analysis uses the portable canonical weights exported by both backends and
replays them with NumPy.  This keeps the representation lab backend agnostic:
the same layer activations, PCA projections, TDA summaries and input gradients
work for PyTorch and NumPy checkpoints.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np

from .nn import _act, _act_grad

try:  # optional, installed through requirements
    from ripser import ripser as _ripser

    TDA_AVAILABLE = True
except Exception:  # pragma: no cover - depends on platform
    _ripser = None
    TDA_AVAILABLE = False


def _pairs(widths: list[int], arrays: list[np.ndarray], start: int = 0):
    pairs = []
    pos = start
    for fan_in, fan_out in zip(widths[:-1], widths[1:]):
        pairs.append((arrays[pos], arrays[pos + 1]))
        pos += 2
    return pairs


def _pca3(points: np.ndarray) -> dict[str, Any]:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] == 0:
        return {"coords": [], "explained": [0.0, 0.0, 0.0], "center": []}
    center = points.mean(axis=0, keepdims=True)
    centered = points - center
    try:
        u, s, _vt = np.linalg.svd(centered, full_matrices=False)
        coords = u[:, :3] * s[:3]
        total = float(np.sum(s * s)) or 1.0
        explained = [float(v) / total for v in (s[:3] ** 2)]
    except np.linalg.LinAlgError:
        coords = centered[:, :3]
        explained = [1.0, 0.0, 0.0]
    if coords.shape[1] < 3:
        coords = np.pad(coords, ((0, 0), (0, 3 - coords.shape[1])))
    return {
        "coords": coords.tolist(),
        "explained": explained,
        "center": center.reshape(-1).tolist(),
    }


def _align_coords(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Rotate/reflect + scale a PCA frame onto the previous layer frame."""
    previous = np.asarray(previous, dtype=np.float64)
    current = np.asarray(current, dtype=np.float64)
    n = min(len(previous), len(current))
    if n < 2 or previous.shape[1] != current.shape[1]:
        return current
    a = previous[:n]
    b = current[:n]
    try:
        u, _s, vt = np.linalg.svd(b.T @ a)
        rot = u @ vt
        aligned = current @ rot
        # Scale only, never center-shift: the origin is meaningful in PCA.
        prev_rms = float(np.sqrt(np.mean(a * a)))
        curr_rms = float(np.sqrt(np.mean(aligned[:n] * aligned[:n])))
        if curr_rms > 1e-9 and prev_rms > 1e-9:
            aligned = aligned * (prev_rms / curr_rms)
        return aligned
    except np.linalg.LinAlgError:
        return current


def _circuits(
    model: "ActivationModel",
    entries: list[dict[str, Any]],
    matrices: list[np.ndarray],
    targets: np.ndarray,
    top_k: int = 4,
) -> dict[str, Any]:
    """Find a small target-specific circuit through the dense head.

    Nodes are units whose activation correlates with one Betti component.
    Edges are the actual canonical weights between consecutive selected units.
    This is deliberately small and auditable, not a full attribution graph.
    """
    by_id = {item["id"]: (item, matrix) for item, matrix in zip(entries, matrices)}
    chain: list[tuple[str, np.ndarray, int | None]] = []
    if model.mode == "deepsets" and "pool" in by_id:
        chain.append(("pool", by_id["pool"][1], None))
    elif model.mode != "deepsets" and "input_flat" in by_id:
        chain.append(("input_flat", by_id["input_flat"][1], None))
    for idx in range(len(model.head)):
        lid = "out" if idx == len(model.head) - 1 else f"head{idx}"
        if lid in by_id:
            chain.append((lid, by_id[lid][1], idx))
    if not chain:
        return {"dimensions": {}, "available": False}
    targets = np.asarray(targets, dtype=np.float64)
    yc = targets - targets.mean(axis=0, keepdims=True)
    ystd = yc.std(axis=0)
    ystd[ystd < 1e-8] = 1.0
    corr_by_layer: dict[str, np.ndarray] = {}
    for lid, matrix, _head_idx in chain:
        x = _standardize(matrix)
        corr_by_layer[lid] = (x.T @ yc) / max(1, len(x)) / ystd
    label_by_id = {item["id"]: item["label"] for item in entries}
    layers = [
        {"id": lid, "label": label_by_id.get(lid, lid), "index": pos}
        for pos, (lid, _matrix, _head_idx) in enumerate(chain)
    ]
    dimensions: dict[str, Any] = {}
    for dim in range(3):
        nodes = []
        node_by_layer: dict[str, list[dict[str, Any]]] = {}
        for pos, (lid, matrix, _head_idx) in enumerate(chain):
            corr = corr_by_layer[lid][:, dim]
            if lid == "out":
                units = [dim]
            else:
                k = min(int(top_k), len(corr))
                units = np.argsort(-np.abs(corr))[:k]
            for unit in units:
                unit = int(unit)
                node = {
                    "id": f"{lid}:{unit}",
                    "layer": lid,
                    "layer_index": pos,
                    "layer_label": label_by_id.get(lid, lid),
                    "unit": unit,
                    "corr": float(corr[unit]),
                    "is_output": lid == "out",
                }
                nodes.append(node)
                node_by_layer.setdefault(lid, []).append(node)
        edges = []
        for pos in range(len(chain) - 1):
            target_head_idx = chain[pos + 1][2]
            if target_head_idx is None:
                continue
            w, _b = model.head[target_head_idx]
            for src in node_by_layer.get(chain[pos][0], []):
                for dst in node_by_layer.get(chain[pos + 1][0], []):
                    if src["unit"] < w.shape[0] and dst["unit"] < w.shape[1]:
                        value = float(w[src["unit"], dst["unit"]])
                        edges.append({
                            "source": src["id"],
                            "target": dst["id"],
                            "weight": value,
                            "strength": abs(value),
                        })
        edges.sort(key=lambda item: item["strength"], reverse=True)
        edges = edges[:40]
        max_strength = max([item["strength"] for item in edges], default=1.0) or 1.0
        for edge in edges:
            edge["norm"] = float(edge["strength"] / max_strength)
        emergence = None
        for pos, layer in enumerate(layers):
            layer_nodes = [n for n in nodes if n["layer_index"] == pos and not n["is_output"]]
            if layer_nodes and max(abs(n["corr"]) for n in layer_nodes) >= 0.4:
                emergence = layer
                break
        dimensions[str(dim)] = {
            "dim": dim,
            "label": ["b₀", "b₁", "b₂"][dim],
            "nodes": nodes,
            "edges": edges,
            "layers": layers,
            "emergence_layer": emergence,
            "max_corr": max([abs(n["corr"]) for n in nodes], default=0.0),
        }
    return {"available": True, "dimensions": dimensions, "top_k": int(top_k)}


def _pairwise(points: np.ndarray) -> np.ndarray:
    diff = points[:, None, :] - points[None, :, :]
    return np.linalg.norm(diff, axis=2)


def _tda(points: np.ndarray, epsilon: float | None, maxdim: int) -> dict[str, Any]:
    points = np.asarray(points, dtype=np.float64)
    if points.shape[0] > 256:
        idx = np.linspace(0, points.shape[0] - 1, 256).astype(int)
        points = points[idx]
    if not TDA_AVAILABLE:
        return {"available": False, "reason": "ripser ist nicht installiert"}
    if points.shape[0] < 3:
        return {"available": True, "betti": [len(points), 0, 0], "intervals": [], "epsilon": 0.0, "suggestion": 0.0}
    try:
        distances = _pairwise(points)
        upper = distances[np.triu_indices(len(points), 1)]
        suggestion = float(np.percentile(upper, 25)) if len(upper) else 0.0
        eps = float(epsilon) if epsilon is not None and np.isfinite(epsilon) else suggestion
        # Pass a distance matrix explicitly. High-dimensional representations
        # often have more features than examples; ripser's heuristic warning
        # ("did you mean to transpose?") is irrelevant here and only noise.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*more columns than rows.*")
            dgms = _ripser(distances, maxdim=maxdim, distance_matrix=True)["dgms"]
        betti = [0, 0, 0]
        intervals: list[dict[str, Any]] = []
        for dim, dgm in enumerate(dgms[:3]):
            for birth, death in dgm:
                death_f = float(death) if np.isfinite(death) else float("inf")
                if birth <= eps < death_f:
                    betti[dim] += 1
                if dim == 0 or (death_f - birth) > 0:
                    intervals.append(
                        {
                            "dim": dim,
                            "birth": float(birth),
                            "death": None if not np.isfinite(death) else float(death),
                            "persistence": None if not np.isfinite(death) else float(death - birth),
                        }
                    )
        intervals.sort(
            key=lambda item: (item["persistence"] is None, item["persistence"] or 1e9),
            reverse=True,
        )
        finite_deaths = [item["death"] for item in intervals if item["death"] is not None]
        return {
            "available": True,
            "epsilon": eps,
            "suggestion": suggestion,
            "betti": betti,
            "maxdim": int(maxdim),
            "intervals": intervals[:80],
            "max_death": max(finite_deaths) if finite_deaths else eps,
            "n_points": int(len(points)),
        }
    except Exception as exc:  # pragma: no cover - defensive
        return {"available": False, "reason": f"TDA fehlgeschlagen: {exc}"}


class ActivationModel:
    def __init__(self, arch: dict[str, Any], activation: str, arrays: list[np.ndarray]):
        self.mode = str(arch["mode"])
        self.widths = [int(w) for w in arch["widths"]]
        self.encoder_width = int(arch.get("encoder_width", 0))
        self.n_points = int(arch["n_points"])
        self.activation = activation
        self.encoder_activation = str(arch.get("encoder_activation", activation))
        raw_acts = [str(a) for a in arch.get("activations", [])]
        self.head_activations = raw_acts or [activation]
        self.arrays = [np.asarray(a, dtype=np.float32) for a in arrays]
        if self.mode == "deepsets":
            self.w1, self.b1 = self.arrays[0], self.arrays[1]
            self.w2, self.b2 = self.arrays[2], self.arrays[3]
            self.head = _pairs(self.widths, self.arrays, 4)
        else:
            self.head = _pairs(self.widths, self.arrays, 0)

    # ------------------------------------------------------------- catalogue
    def catalog(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        if self.mode == "deepsets":
            items += [
                {"id": "input", "label": "Input · Punkte", "source": "points", "shape": [self.n_points, 3], "kind": "input"},
                {"id": "enc1_pre", "label": "Encoder 1 · pre", "source": "points", "shape": [self.n_points, self.encoder_width], "kind": "pre", "weight": "enc1"},
                {"id": "enc1", "label": "Encoder 1 · post", "source": "points", "shape": [self.n_points, self.encoder_width], "kind": "post", "activation": self.activation, "weight": "enc1"},
                {"id": "enc2_pre", "label": "Encoder 2 · pre", "source": "points", "shape": [self.n_points, self.encoder_width], "kind": "pre", "weight": "enc2"},
                {"id": "enc2", "label": "Encoder 2 · post", "source": "points", "shape": [self.n_points, self.encoder_width], "kind": "post", "activation": self.activation, "weight": "enc2"},
                {"id": "input_flat", "label": "Input · flach", "source": "examples", "shape": [self.n_points * 3], "kind": "input"},
                {"id": "enc1_pre_mean", "label": "Encoder 1 · pre-mean", "source": "examples", "shape": [self.encoder_width], "kind": "pre", "weight": "enc1"},
                {"id": "enc1_mean", "label": "Encoder 1 · mean", "source": "examples", "shape": [self.encoder_width], "kind": "post", "activation": self.activation, "weight": "enc1"},
                {"id": "enc2_pre_mean", "label": "Encoder 2 · pre-mean", "source": "examples", "shape": [self.encoder_width], "kind": "pre", "weight": "enc2"},
                {"id": "enc2_mean", "label": "Encoder 2 · mean", "source": "examples", "shape": [self.encoder_width], "kind": "post", "activation": self.activation, "weight": "enc2"},
                {"id": "pool", "label": "Pool · mean+max", "source": "examples", "shape": [2 * self.encoder_width], "kind": "pool"},
            ]
            start = 0
            for idx, (w, _b) in enumerate(self.head):
                items.append({"id": f"head{idx}_pre", "label": f"Head {idx + 1} · pre", "source": "examples", "shape": [int(w.shape[1])], "kind": "pre", "weight": f"head{idx}"})
                is_last = idx == len(self.head) - 1
                items.append({"id": f"head{idx}" if not is_last else "out", "label": "Betti-Output" if is_last else f"Head {idx + 1} · post", "source": "examples", "shape": [int(w.shape[1])], "kind": "output" if is_last else "post", "activation": None if is_last else self.activation, "weight": f"head{idx}"})
        else:
            items += [
                {"id": "input", "label": "Input · Punkte", "source": "points", "shape": [self.n_points, 3], "kind": "input"},
                {"id": "input_flat", "label": "Input · flach", "source": "examples", "shape": [self.n_points * 3], "kind": "input"},
            ]
            for idx, (w, _b) in enumerate(self.head):
                items.append({"id": f"head{idx}_pre", "label": f"Dense {idx + 1} · pre", "source": "examples", "shape": [int(w.shape[1])], "kind": "pre", "weight": f"head{idx}"})
                is_last = idx == len(self.head) - 1
                items.append({"id": f"head{idx}" if not is_last else "out", "label": "Betti-Output" if is_last else f"Dense {idx + 1} · post", "source": "examples", "shape": [int(w.shape[1])], "kind": "output" if is_last else "post", "activation": None if is_last else self.activation, "weight": f"head{idx}"})
        return items

    def _weights(self, key: str | None):
        if key is None:
            return None
        if key == "enc1":
            return self.w1, self.b1
        if key == "enc2":
            return self.w2, self.b2
        if key.startswith("head"):
            idx = int(key[4:])
            return self.head[idx]
        return None

    # ------------------------------------------------------------- forward
    def _deepsets_forward(self, x: np.ndarray):
        if x.ndim == 2:
            x3 = x.reshape(-1, self.n_points, 3)
        else:
            x3 = x
        z1 = x3 @ self.w1 + self.b1
        h1 = _act(self.encoder_activation, z1)
        z2 = h1 @ self.w2 + self.b2
        h2 = _act(self.encoder_activation, z2)
        mean = h2.mean(axis=1)
        maxv = h2.max(axis=1)
        pooled = np.concatenate([mean, maxv], axis=1)
        acts = [pooled]
        pres = []
        a = pooled
        for idx, (w, b) in enumerate(self.head):
            z = a @ w + b
            pres.append(z)
            act = self.head_activations[idx] if idx < len(self.head_activations) else self.activation
            a = z if idx == len(self.head) - 1 else _act(act, z)
            acts.append(a)
        return {
            "x": x3, "z1": z1, "h1": h1, "z2": z2, "h2": h2,
            "mean": mean, "max": maxv, "pool": pooled, "acts": acts, "pres": pres,
        }

    def _flat_forward(self, x: np.ndarray):
        acts = [x]
        pres = []
        a = x
        for idx, (w, b) in enumerate(self.head):
            z = a @ w + b
            pres.append(z)
            act = self.head_activations[idx] if idx < len(self.head_activations) else self.activation
            a = z if idx == len(self.head) - 1 else _act(act, z)
            acts.append(a)
        return {"acts": acts, "pres": pres}

    def representations(self, layer_id: str, xs: np.ndarray, source: str) -> np.ndarray:
        xs = np.asarray(xs, dtype=np.float32)
        if self.mode == "deepsets":
            cache = self._deepsets_forward(xs)
            if source == "points":
                if layer_id == "input":
                    return cache["x"][0]
                if layer_id == "enc1_pre":
                    return cache["z1"][0]
                if layer_id == "enc1":
                    return cache["h1"][0]
                if layer_id == "enc2_pre":
                    return cache["z2"][0]
                if layer_id == "enc2":
                    return cache["h2"][0]
                raise ValueError(f"Layer {layer_id} ist keine Punkt-Repräsentation")
            if layer_id == "input_flat":
                return xs
            if layer_id == "enc1_pre_mean":
                return cache["z1"].mean(axis=1)
            if layer_id == "enc1_mean":
                return cache["h1"].mean(axis=1)
            if layer_id == "enc2_pre_mean":
                return cache["z2"].mean(axis=1)
            if layer_id == "enc2_mean":
                return cache["h2"].mean(axis=1)
            if layer_id == "pool":
                return cache["pool"]
            if layer_id.startswith("head"):
                idx = int(layer_id[4:].replace("_pre", ""))
                return cache["pres"][idx] if layer_id.endswith("_pre") else cache["acts"][idx + 1]
            if layer_id == "out":
                return cache["acts"][-1]
            raise ValueError(f"Unbekannter Layer {layer_id}")
        cache = self._flat_forward(xs)
        if source == "points":
            if layer_id == "input":
                return xs.reshape(-1, self.n_points, 3)[0]
            raise ValueError("Flaches MLP hat keine Punkt-Layer")
        if layer_id == "input_flat":
            return xs
        if layer_id.startswith("head"):
            idx = int(layer_id[4:].replace("_pre", ""))
            return cache["pres"][idx] if layer_id.endswith("_pre") else cache["acts"][idx + 1]
        if layer_id == "out":
            return cache["acts"][-1]
        raise ValueError(f"Unbekannter Layer {layer_id}")

    # ------------------------------------------------------------- gradients
    def input_gradient(self, x: np.ndarray, output_index: int) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32).reshape(1, -1)
        if self.mode == "deepsets":
            cache = self._deepsets_forward(x)
            z1, h1, z2, h2 = cache["z1"], cache["h1"], cache["z2"], cache["h2"]
            acts, pres = cache["acts"], cache["pres"]
            dA = np.zeros_like(acts[-1])
            dA[0, output_index] = 1.0
            dZ = dA
            for idx in range(len(self.head) - 1, -1, -1):
                w, _b = self.head[idx]
                if idx > 0:
                    dZ = (dZ @ w.T) * _act_grad(
                        self.head_activations[idx - 1] if idx - 1 < len(self.head_activations) else self.activation,
                        pres[idx - 1],
                    )
            d_pool = dZ @ self.head[0][0].T
            enc = self.encoder_width
            batch, n_pts, _ = h2.shape
            d_mean = d_pool[:, :enc] / n_pts
            d_max = d_pool[:, enc:]
            dh2 = np.broadcast_to(d_mean[:, None, :], (batch, n_pts, enc)).copy()
            argmax = h2.argmax(axis=1)
            dh2[np.arange(batch)[:, None], argmax, np.arange(enc)[None, :]] += d_max
            dZ2 = dh2 * _act_grad(self.encoder_activation, z2)
            dZ1 = (dZ2 @ self.w2.T) * _act_grad(self.encoder_activation, z1)
            return (dZ1 @ self.w1.T)[0]
        cache = self._flat_forward(x)
        acts, pres = cache["acts"], cache["pres"]
        dA = np.zeros_like(acts[-1])
        dA[0, output_index] = 1.0
        dZ = dA
        for idx in range(len(self.head) - 1, -1, -1):
            w, _b = self.head[idx]
            if idx > 0:
                act = self.head_activations[idx - 1] if idx - 1 < len(self.head_activations) else self.activation
                dZ = (dZ @ w.T) * _act_grad(act, pres[idx - 1])
            else:
                return (dZ @ w.T)[0].reshape(self.n_points, 3)
        return np.zeros((self.n_points, 3), dtype=np.float32)

    # ------------------------------------------------------------- formulas
    def formulas(self, layer_id: str) -> dict[str, Any]:
        layer = next((item for item in self.catalog() if item["id"] == layer_id), None)
        if self.mode == "deepsets":
            forward = (
                "h⁽¹⁾ = φ(X W⁽ᵉ¹⁾ + b⁽ᵉ¹⁾)\n"
                "h⁽²⁾ = φ(h⁽¹⁾ W⁽ᵉ²⁾ + b⁽ᵉ²⁾)\n"
                "p = [meanᵢ(hᵢ⁽²⁾) ; maxᵢ(hᵢ⁽²⁾)]\n"
                "a⁽⁰⁾ = p,  a⁽ˡ⁾ = φ(a⁽ˡ⁻¹⁾ W⁽ˡ⁾ + b⁽ˡ⁾)\n"
                "ŷ = a⁽ᴸ⁾"
            )
        else:
            forward = (
                "a⁽⁰⁾ = vec(X) ∈ R^{N·3}\n"
                "a⁽ˡ⁾ = φ(a⁽ˡ⁻¹⁾ W⁽ˡ⁾ + b⁽ˡ⁾)\n"
                "ŷ = a⁽ᴸ⁾"
            )
        weights = self._weights(layer.get("weight") if layer else None)
        weight_info = None
        if weights is not None:
            w, b = weights
            weight_info = {
                "shape": [int(w.shape[0]), int(w.shape[1])],
                "norm": float(np.linalg.norm(w)),
                "bias_norm": float(np.linalg.norm(b)),
                "singular_values": [float(v) for v in np.linalg.svd(w, compute_uv=False)[:6]],
                "preview_w": w[:4, :4].round(4).tolist(),
                "preview_b": b[:4].round(4).tolist(),
            }
        return {
            "forward": forward,
            "selected": (
                "z = x W + b,  a = φ(z)"
                if layer and layer.get("kind") in ("pre", "post", "output")
                else "Repräsentation ohne eigene affine Abbildung"
            ),
            "gradient": "∂ŷₖ/∂xᵢ = Kettenregel durch alle Dense- und Pooling-Schichten",
            "activation": self.activation,
            "weight": weight_info,
            "layer": layer,
        }


# --------------------------------------------------------- mechanism probes
def _standardize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    mean = matrix.mean(axis=0, keepdims=True)
    std = matrix.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return (matrix - mean) / std


def _ridge_cv(matrix: np.ndarray, targets: np.ndarray, folds: int = 5, alpha: float = 1.0) -> dict[str, Any]:
    matrix = np.asarray(matrix, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    n = len(matrix)
    if n < 4:
        return {"mae": [None, None, None], "r2": None, "exact": None, "n": n}
    folds = max(2, min(folds, n))
    rng = np.random.default_rng(1234)
    order = rng.permutation(n)
    buckets = np.array_split(order, folds)
    pred = np.zeros_like(targets)
    for bucket in buckets:
        test = np.zeros(n, dtype=bool)
        test[bucket] = True
        train = ~test
        if not test.any() or not train.any():
            continue
        xtr = _standardize(matrix[train])
        xte = _standardize(matrix[test])
        ytr = targets[train]
        yte = targets[test]
        xc = xtr - xtr.mean(axis=0, keepdims=True)
        ymean = ytr.mean(axis=0, keepdims=True)
        yc = ytr - ymean
        try:
            u, s, vt = np.linalg.svd(xc, full_matrices=False)
            shrink = s / (s * s + alpha)
            coef = vt.T @ (shrink[:, None] * (u.T @ yc))
            pred[test] = (xte - xte.mean(axis=0, keepdims=True)) @ coef + ymean
        except np.linalg.LinAlgError:
            pred[test] = np.nan
    valid = np.isfinite(pred).all(axis=1)
    if not valid.any():
        return {"mae": [None, None, None], "r2": None, "exact": None, "n": n}
    mae = np.mean(np.abs(pred[valid] - targets[valid]), axis=0)
    total = np.sum((targets[valid] - targets[valid].mean(axis=0)) ** 2)
    r2 = None if total <= 1e-12 else 1.0 - float(np.sum((pred[valid] - targets[valid]) ** 2) / total)
    rounded = np.maximum(np.floor(pred[valid] + 0.5), 0.0)
    exact = float(np.mean(np.all(rounded == targets[valid], axis=1)))
    return {
        "mae": [float(v) for v in mae],
        "mae_mean": float(np.mean(mae)),
        "r2": r2,
        "exact": exact,
        "n": int(valid.sum()),
    }


def _knn_cv(matrix: np.ndarray, targets: np.ndarray, k: int = 5) -> dict[str, Any]:
    matrix = _standardize(matrix)
    targets = np.asarray(targets, dtype=np.float64)
    n = len(matrix)
    if n < 3:
        return {"mae_mean": None, "exact": None}
    k = max(1, min(k, n - 1))
    diff = matrix[:, None, :] - matrix[None, :, :]
    distances = np.linalg.norm(diff, axis=2)
    np.fill_diagonal(distances, np.inf)
    nearest = np.argsort(distances, axis=1)[:, :k]
    pred = targets[nearest].mean(axis=1)
    mae = float(np.mean(np.abs(pred - targets)))
    rounded = np.maximum(np.floor(pred + 0.5), 0.0)
    exact = float(np.mean(np.all(rounded == targets, axis=1)))
    return {"mae_mean": mae, "exact": exact}


def _intrinsic(matrix: np.ndarray) -> dict[str, Any]:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape[0] < 2:
        return {"participation": 0.0, "effective_rank": 0.0, "explained": [0.0, 0.0, 0.0]}
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    try:
        s = np.linalg.svd(centered, compute_uv=False)
    except np.linalg.LinAlgError:
        return {"participation": 0.0, "effective_rank": 0.0, "explained": [0.0, 0.0, 0.0]}
    eig = s * s
    total = float(eig.sum())
    if total <= 1e-12:
        return {"participation": 0.0, "effective_rank": 0.0, "explained": [0.0, 0.0, 0.0]}
    participation = float(total * total / max(1e-12, float(np.sum(eig * eig))))
    probs = eig / total
    probs = probs[probs > 1e-12]
    effective = float(np.exp(-float(np.sum(probs * np.log(probs)))))
    explained = [float(v) for v in (eig[:3] / total)]
    return {"participation": participation, "effective_rank": effective, "explained": explained}


def _linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    num = float(np.linalg.norm(x.T @ y, "fro") ** 2)
    den = float(np.linalg.norm(x.T @ x, "fro") * np.linalg.norm(y.T @ y, "fro"))
    return 0.0 if den <= 1e-12 else num / den


def _cka_matrix(matrices: list[np.ndarray]) -> list[list[float]]:
    # Linear CKA can be computed on centered sample Gram matrices.  This is
    # mathematically identical to the feature-space formulation but avoids
    # 100 high-dimensional x.T @ y products for every layer sweep.
    grams = []
    norms = []
    for matrix in matrices:
        x = np.asarray(matrix, dtype=np.float64)
        x = x - x.mean(axis=0, keepdims=True)
        gram = x @ x.T
        grams.append(gram)
        norms.append(float(np.linalg.norm(gram)))
    out = []
    for i, gi in enumerate(grams):
        row = []
        for j, gj in enumerate(grams):
            den = norms[i] * norms[j]
            row.append(0.0 if den <= 1e-12 else float(np.sum(gi * gj) / den))
        out.append(row)
    return out


def _neuron_atlas(matrix: np.ndarray, targets: np.ndarray) -> dict[str, Any]:
    matrix = _standardize(matrix)
    targets = np.asarray(targets, dtype=np.float64)
    n = len(matrix)
    if n < 3:
        return {"units": []}
    yc = targets - targets.mean(axis=0, keepdims=True)
    ystd = yc.std(axis=0)
    ystd[ystd < 1e-8] = 1.0
    corr = (matrix.T @ yc) / max(1, n) / ystd
    units = []
    for dim in range(3):
        order = np.argsort(-np.abs(corr[:, dim]))[:6]
        for idx in order:
            units.append(
                {
                    "unit": int(idx),
                    "dim": int(dim),
                    "corr": float(corr[idx, dim]),
                }
            )
    return {"units": units}
