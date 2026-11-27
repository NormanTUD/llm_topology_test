"""Offline/live introspection of a trained Topo Lab network.

The analysis uses the portable canonical weights exported by both backends and
replays them with NumPy.  This keeps the representation lab backend agnostic:
the same layer activations, PCA projections, TDA summaries and input gradients
work for PyTorch and NumPy checkpoints.
"""

from __future__ import annotations

import math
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
        dgms = _ripser(points, maxdim=maxdim, distance_matrix=False)["dgms"]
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
                {"id": "enc1_mean", "label": "Encoder 1 · mean", "source": "examples", "shape": [self.encoder_width], "kind": "post", "activation": self.activation, "weight": "enc1"},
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
        h1 = _act(self.activation, z1)
        z2 = h1 @ self.w2 + self.b2
        h2 = _act(self.activation, z2)
        mean = h2.mean(axis=1)
        maxv = h2.max(axis=1)
        pooled = np.concatenate([mean, maxv], axis=1)
        acts = [pooled]
        pres = []
        a = pooled
        for idx, (w, b) in enumerate(self.head):
            z = a @ w + b
            pres.append(z)
            a = z if idx == len(self.head) - 1 else _act(self.activation, z)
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
            a = z if idx == len(self.head) - 1 else _act(self.activation, z)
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
            if layer_id == "enc1_mean":
                return cache["h1"].mean(axis=1)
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
                    dZ = (dZ @ w.T) * _act_grad(self.activation, pres[idx - 1])
            d_pool = dZ @ self.head[0][0].T
            enc = self.encoder_width
            batch, n_pts, _ = h2.shape
            d_mean = d_pool[:, :enc] / n_pts
            d_max = d_pool[:, enc:]
            dh2 = np.broadcast_to(d_mean[:, None, :], (batch, n_pts, enc)).copy()
            argmax = h2.argmax(axis=1)
            dh2[np.arange(batch)[:, None], argmax, np.arange(enc)[None, :]] += d_max
            dZ2 = dh2 * _act_grad(self.activation, z2)
            dZ1 = (dZ2 @ self.w2.T) * _act_grad(self.activation, z1)
            return (dZ1 @ self.w1.T)[0]
        cache = self._flat_forward(x)
        acts, pres = cache["acts"], cache["pres"]
        dA = np.zeros_like(acts[-1])
        dA[0, output_index] = 1.0
        dZ = dA
        for idx in range(len(self.head) - 1, -1, -1):
            w, _b = self.head[idx]
            if idx > 0:
                dZ = (dZ @ w.T) * _act_grad(self.activation, pres[idx - 1])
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
