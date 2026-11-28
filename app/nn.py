"""Dense topology models with a PyTorch backend and a NumPy fallback.

Two input encoders are available:

* ``deepsets`` - a shared dense per-point encoder followed by mean+max pooling
  and a configurable dense head.  Permutation invariant, ideal for point clouds.
* ``flatten``  - the classic dense MLP over all ``N*3`` coordinates.

PyTorch is used whenever it is importable.  On musl/Alpine, where no wheels
exist, the NumPy autograd implementation keeps everything functional.
"""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np

from .config import ACTIVATIONS

try:  # pragma: no cover - platform dependent
    import torch
    from torch import nn as _torch_nn

    torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
    TORCH_AVAILABLE = True
    BACKEND_NAME = "PyTorch · CPU"
except Exception:  # pragma: no cover - platform dependent
    torch = None  # type: ignore[assignment]
    _torch_nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False
    BACKEND_NAME = "NumPy · Autograd"


def estimate_params(widths: list[int]) -> int:
    return sum(widths[i] * widths[i + 1] + widths[i + 1] for i in range(len(widths) - 1))


def sample_architecture(
    net_cfg: Any, input_dim: int, output_dim: int, rng: np.random.Generator
) -> dict[str, Any]:
    if net_cfg.arch_mode == "manual":
        hidden = [int(w) for w in net_cfg.manual_widths]
    else:
        n_layers = int(rng.integers(net_cfg.layers_min, net_cfg.layers_max + 1))
        hidden = [
            int(rng.integers(net_cfg.width_min, net_cfg.width_max + 1))
            for _ in range(n_layers)
        ]
    mode = str(getattr(net_cfg, "encoder", "deepsets"))
    encoder_width = int(getattr(net_cfg, "encoder_width", 64))
    n_points = max(1, int(input_dim) // 3)
    if mode == "deepsets":
        widths = [2 * encoder_width, *hidden, int(output_dim)]
    else:
        widths = [int(input_dim), *hidden, int(output_dim)]
    global_activation = str(getattr(net_cfg, "activation", "relu"))
    raw_acts = [str(a) for a in getattr(net_cfg, "layer_activations", [])]
    raw_acts = [a for a in raw_acts if a in ACTIVATIONS]
    if mode == "flatten" and getattr(net_cfg, "arch_mode", "range") == "range":
        layer_acts = [global_activation] * len(hidden)
    else:
        layer_acts = raw_acts[: len(hidden)]
        while len(layer_acts) < len(hidden):
            layer_acts.append(global_activation)
    return {
        "mode": mode,
        "widths": [int(w) for w in widths],
        "encoder_width": encoder_width,
        "n_points": n_points,
        "activation": global_activation,
        "encoder_activation": global_activation,
        "activations": [*layer_acts, global_activation],
    }


# --------------------------------------------------------------------- numpy
def _act(name: str, x: np.ndarray) -> np.ndarray:
    if name == "relu":
        return np.maximum(x, 0.0)
    if name == "leaky_relu":
        return np.where(x >= 0.0, x, 0.01 * x)
    if name == "tanh":
        return np.tanh(x)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    if name == "silu":
        s = 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
        return x * s
    if name == "sin":
        return np.sin(x)
    if name == "gelu":
        return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))
    return np.maximum(x, 0.0)


def _act_grad(name: str, x: np.ndarray) -> np.ndarray:
    if name == "relu":
        return (x > 0.0).astype(np.float32)
    if name == "leaky_relu":
        return np.where(x >= 0.0, 1.0, 0.01).astype(np.float32)
    if name == "tanh":
        t = np.tanh(x)
        return (1.0 - t * t).astype(np.float32)
    if name == "sigmoid":
        s = 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
        return (s * (1.0 - s)).astype(np.float32)
    if name == "silu":
        s = 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
        return (s * (1.0 + x * (1.0 - s))).astype(np.float32)
    if name == "sin":
        return np.cos(x).astype(np.float32)
    if name == "gelu":
        c = math.sqrt(2.0 / math.pi)
        inner = c * (x + 0.044715 * x ** 3)
        t = np.tanh(inner)
        return (
            0.5 * (1.0 + t)
            + 0.5 * x * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044715 * x * x)
        ).astype(np.float32)
    return (x > 0.0).astype(np.float32)


def _loss(pred: np.ndarray, target: np.ndarray, kind: str) -> tuple[float, np.ndarray]:
    diff = pred - target
    if kind == "huber":
        delta = 1.0
        absd = np.abs(diff)
        loss = np.mean(np.where(absd <= delta, 0.5 * diff * diff, delta * (absd - 0.5 * delta)))
        grad = np.where(absd <= delta, diff, delta * np.sign(diff)) / diff.size
        return float(loss), grad.astype(np.float32)
    loss = float(np.mean(diff * diff))
    grad = (2.0 * diff / diff.size).astype(np.float32)
    return loss, grad


def _clip_grads(grads: list[np.ndarray], clip: float) -> None:
    if not clip or clip <= 0:
        return
    norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
    if norm > clip:
        scale = clip / (norm + 1e-12)
        for idx in range(len(grads)):
            grads[idx] = grads[idx] * scale


def _update(
    params: list[np.ndarray],
    grads: list[np.ndarray],
    m: list[np.ndarray],
    v: list[np.ndarray],
    t: int,
    optimizer: str,
    lr: float,
    weight_decay: float,
) -> None:
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for p, g, mm, vv in zip(params, grads, m, v):
        if optimizer in ("adam", "adamw"):
            mm *= beta1
            mm += (1.0 - beta1) * g
            vv *= beta2
            vv += (1.0 - beta2) * g * g
            mhat = mm / (1.0 - beta1 ** t)
            vhat = vv / (1.0 - beta2 ** t)
            p -= lr * mhat / (np.sqrt(vhat) + eps)
            if weight_decay:
                p -= lr * weight_decay * p
        else:
            if weight_decay:
                g = g + weight_decay * p
            p -= lr * g


class _NumpyBase:
    backend = "numpy"

    def __init__(self, activation: str):
        self.activation = activation
        self.optimizer = "adam"
        self.lr = 1e-3
        self.weight_decay = 0.0
        self.t = 0

    def set_optimizer(self, name: str) -> None:
        if name != self.optimizer:
            self.optimizer = name
            self._reset_opt()

    def set_train_params(self, lr: float, weight_decay: float) -> None:
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)

    def _init_opt(self) -> None:
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]

    def _reset_opt(self) -> None:
        self.t = 0
        self._init_opt()

    def _apply(self, grads: list[np.ndarray], grad_clip: float) -> None:
        _clip_grads(grads, grad_clip)
        self.t += 1
        _update(self.params, grads, self.m, self.v, self.t, self.optimizer, self.lr, self.weight_decay)


class NumpyFlat(_NumpyBase):
    def __init__(self, widths: list[int], activation: str, seed: int, activations: list[str] | None = None):
        super().__init__(activation)
        self.mode = "flatten"
        self.widths = [int(w) for w in widths]
        n_layers = len(self.widths) - 1
        self.activations = (activations or [activation] * n_layers)[:n_layers]
        while len(self.activations) < n_layers:
            self.activations.append(activation)
        self.n_points = -1
        self.encoder_width = 0
        rng = np.random.default_rng(seed)
        self.params: list[np.ndarray] = []
        scale_kind = 2.0 if activation in ("relu", "leaky_relu", "gelu", "silu") else 1.0
        for fan_in, fan_out in zip(self.widths[:-1], self.widths[1:]):
            bound = math.sqrt(scale_kind / max(1, fan_in))
            self.params.append(rng.normal(0.0, bound, size=(fan_in, fan_out)).astype(np.float32))
            self.params.append(np.zeros(fan_out, dtype=np.float32))
        self._init_opt()

    @property
    def num_params(self) -> int:
        return int(sum(p.size for p in self.params))

    def _forward(self, x: np.ndarray):
        acts = [x]
        pres: list[np.ndarray] = []
        a = x
        n_layers = len(self.params) // 2
        for idx in range(n_layers):
            w = self.params[idx * 2]
            b = self.params[idx * 2 + 1]
            z = a @ w + b
            pres.append(z)
            a = z if idx == n_layers - 1 else _act(self.activations[idx], z)
            acts.append(a)
        return a, pres, acts

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self._forward(np.asarray(x, dtype=np.float32))[0]

    def export_arrays(self) -> list[np.ndarray]:
        return [p.copy() for p in self.params]

    def import_arrays(self, arrays: list[np.ndarray]) -> None:
        if len(arrays) != len(self.params):
            raise ValueError(
                f"Modell hat {len(self.params)} Parameter-Arrays, Datei enthält {len(arrays)}"
            )
        for param, array in zip(self.params, arrays):
            array = np.asarray(array, dtype=np.float32)
            if tuple(array.shape) != tuple(param.shape):
                raise ValueError(f"Shape-Mismatch: {array.shape} != {param.shape}")
            param[...] = array

    def eval_loss(self, x: np.ndarray, y: np.ndarray, kind: str) -> float:
        loss, _ = _loss(self.predict(x), np.asarray(y, dtype=np.float32), kind)
        return loss

    def train_batch(self, x: np.ndarray, y: np.ndarray, loss_kind: str, grad_clip: float) -> float:
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        pred, pres, acts = self._forward(x)
        loss, dA = _loss(pred, y, loss_kind)
        n_layers = len(self.params) // 2
        grads: list[np.ndarray] = [np.zeros(1)] * (n_layers * 2)
        dZ = dA
        for idx in range(n_layers - 1, -1, -1):
            w = self.params[idx * 2]
            dW = acts[idx].T @ dZ
            db = dZ.sum(axis=0)
            grads[idx * 2] = dW.astype(np.float32)
            grads[idx * 2 + 1] = db.astype(np.float32)
            if idx > 0:
                dZ = (dZ @ w.T) * _act_grad(self.activations[idx - 1], pres[idx - 1])
        self._apply(grads, grad_clip)
        return loss


class NumpyDeepSets(_NumpyBase):
    def __init__(self, widths: list[int], activation: str, seed: int, encoder_width: int, n_points: int, activations: list[str] | None = None, encoder_activation: str | None = None):
        super().__init__(activation)
        self.mode = "deepsets"
        self.widths = [int(w) for w in widths]
        self.encoder_width = int(encoder_width)
        self.n_points = int(n_points)
        self.encoder_activation = encoder_activation or activation
        n_head = len(self.widths) - 1
        self.head_activations = (activations or [activation] * n_head)[:n_head]
        while len(self.head_activations) < n_head:
            self.head_activations.append(activation)
        rng = np.random.default_rng(seed)
        scale_kind = 2.0 if activation in ("relu", "leaky_relu", "gelu", "silu") else 1.0

        def init(fan_in: int, fan_out: int, k: float = scale_kind):
            bound = math.sqrt(k / max(1, fan_in))
            return rng.normal(0.0, bound, size=(fan_in, fan_out)).astype(np.float32), np.zeros(fan_out, dtype=np.float32)

        self.w1, self.b1 = init(3, self.encoder_width)
        self.w2, self.b2 = init(self.encoder_width, self.encoder_width)
        self.head: list[tuple[np.ndarray, np.ndarray]] = []
        for fan_in, fan_out in zip(self.widths[:-1], self.widths[1:]):
            self.head.append(init(fan_in, fan_out, 2.0 if fan_out > 3 else 1.0))
        self.params = [self.w1, self.b1, self.w2, self.b2] + [p for pair in self.head for p in pair]
        self._init_opt()

    @property
    def num_params(self) -> int:
        return int(sum(p.size for p in self.params))

    def _forward(self, x: np.ndarray):
        if x.ndim == 2:
            if x.shape[1] != self.n_points * 3:
                raise ValueError(
                    f"DeepSets erwartet {self.n_points * 3} Inputs pro Beispiel, "
                    f"erhielt {x.shape[1]}"
                )
            x = x.reshape(-1, self.n_points, 3)
        z1 = x @ self.w1 + self.b1
        h1 = _act(self.encoder_activation, z1)
        z2 = h1 @ self.w2 + self.b2
        h2 = _act(self.encoder_activation, z2)
        mean = h2.mean(axis=1)
        maxv = h2.max(axis=1)
        argmax = h2.argmax(axis=1)
        pooled = np.concatenate([mean, maxv], axis=1)
        acts = [pooled]
        pres: list[np.ndarray] = []
        a = pooled
        n_head = len(self.head)
        for idx, (w, b) in enumerate(self.head):
            z = a @ w + b
            pres.append(z)
            a = z if idx == n_head - 1 else _act(self.head_activations[idx], z)
            acts.append(a)
        return a, (x, z1, h1, z2, h2, argmax, pooled, acts, pres)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self._forward(np.asarray(x, dtype=np.float32))[0]

    def export_arrays(self) -> list[np.ndarray]:
        return [p.copy() for p in self.params]

    def import_arrays(self, arrays: list[np.ndarray]) -> None:
        if len(arrays) != len(self.params):
            raise ValueError(
                f"Modell hat {len(self.params)} Parameter-Arrays, Datei enthält {len(arrays)}"
            )
        for param, array in zip(self.params, arrays):
            array = np.asarray(array, dtype=np.float32)
            if tuple(array.shape) != tuple(param.shape):
                raise ValueError(f"Shape-Mismatch: {array.shape} != {param.shape}")
            param[...] = array

    def eval_loss(self, x: np.ndarray, y: np.ndarray, kind: str) -> float:
        loss, _ = _loss(self.predict(x), np.asarray(y, dtype=np.float32), kind)
        return loss

    def train_batch(self, x: np.ndarray, y: np.ndarray, loss_kind: str, grad_clip: float) -> float:
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        pred, (x0, z1, h1, z2, h2, argmax, pooled, acts, pres) = self._forward(x)
        loss, dA = _loss(pred, y, loss_kind)
        n_head = len(self.head)
        head_grads: list[tuple[np.ndarray, np.ndarray]] = []
        dZ = dA
        for idx in range(n_head - 1, -1, -1):
            w, _b = self.head[idx]
            dW = acts[idx].T @ dZ
            db = dZ.sum(axis=0)
            head_grads.append((dW.astype(np.float32), db.astype(np.float32)))
            if idx > 0:
                dZ = (dZ @ w.T) * _act_grad(self.head_activations[idx - 1], pres[idx - 1])
        head_grads.reverse()

        d_pool = dZ @ self.head[0][0].T
        enc = self.encoder_width
        batch, n_pts, _ = h2.shape
        d_mean = d_pool[:, :enc] / n_pts
        d_max = d_pool[:, enc:]
        dh2 = np.broadcast_to(d_mean[:, None, :], (batch, n_pts, enc)).copy()
        bi_idx = np.arange(batch)[:, None]
        feat_idx = np.arange(enc)[None, :]
        dh2[bi_idx, argmax, feat_idx] += d_max
        dZ2 = dh2 * _act_grad(self.encoder_activation, z2)
        dW2 = h1.reshape(-1, enc).T @ dZ2.reshape(-1, enc)
        db2 = dZ2.sum(axis=(0, 1))
        dZ1 = (dZ2 @ self.w2.T) * _act_grad(self.encoder_activation, z1)
        dW1 = x0.reshape(-1, 3).T @ dZ1.reshape(-1, enc)
        db1 = dZ1.sum(axis=(0, 1))
        grads = [dW1.astype(np.float32), db1.astype(np.float32),
                 dW2.astype(np.float32), db2.astype(np.float32)]
        for dW, db in head_grads:
            grads.extend([dW, db])
        self._apply(grads, grad_clip)
        return loss


# ------------------------------------------------------------------- pytorch
if TORCH_AVAILABLE:  # pragma: no branch

    def _torch_act(x: "torch.Tensor", name: str) -> "torch.Tensor":
        if name == "relu":
            return torch.relu(x)
        if name == "leaky_relu":
            return torch.nn.functional.leaky_relu(x, 0.01)
        if name == "tanh":
            return torch.tanh(x)
        if name == "sigmoid":
            return torch.sigmoid(x)
        if name == "silu":
            return torch.nn.functional.silu(x)
        if name == "sin":
            return torch.sin(x)
        if name == "gelu":
            return torch.nn.functional.gelu(x)
        return torch.relu(x)

    class _TorchFlat(_torch_nn.Module):
        def __init__(self, widths: list[int], activation: str, activations: list[str] | None = None):
            super().__init__()
            n_layers = len(widths) - 1
            self.activations = (activations or [activation] * n_layers)[:n_layers]
            while len(self.activations) < n_layers:
                self.activations.append(activation)
            self.layers = _torch_nn.ModuleList(
                [_torch_nn.Linear(widths[i], widths[i + 1]) for i in range(len(widths) - 1)]
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            last = len(self.layers) - 1
            for idx, layer in enumerate(self.layers):
                x = layer(x)
                if idx != last:
                    x = _torch_act(x, self.activations[idx])
            return x

    class _TorchDeepSets(_torch_nn.Module):
        def __init__(self, widths: list[int], activation: str, encoder_width: int, activations: list[str] | None = None, encoder_activation: str | None = None):
            super().__init__()
            self.encoder_activation = encoder_activation or activation
            n_head = len(widths) - 1
            self.head_activations = (activations or [activation] * n_head)[:n_head]
            while len(self.head_activations) < n_head:
                self.head_activations.append(activation)
            self.enc1 = _torch_nn.Linear(3, encoder_width)
            self.enc2 = _torch_nn.Linear(encoder_width, encoder_width)
            self.head = _torch_nn.ModuleList(
                [_torch_nn.Linear(widths[i], widths[i + 1]) for i in range(len(widths) - 1)]
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            x = _torch_act(self.enc1(x), self.encoder_activation)
            x = _torch_act(self.enc2(x), self.encoder_activation)
            pooled = torch.cat([x.mean(dim=1), x.max(dim=1).values], dim=1)
            last = len(self.head) - 1
            for idx, layer in enumerate(self.head):
                pooled = layer(pooled)
                if idx != last:
                    pooled = _torch_act(pooled, self.head_activations[idx])
            return pooled

    class TorchModel:
        backend = "torch"

        def __init__(self, arch: dict[str, Any], activation: str, seed: int):
            torch.manual_seed(seed)
            self.mode = arch["mode"]
            self.widths = [int(w) for w in arch["widths"]]
            self.encoder_width = int(arch.get("encoder_width", 0))
            self.n_points = int(arch.get("n_points", 0))
            self.activation = activation
            acts = arch.get("activations")
            enc_act = arch.get("encoder_activation", activation)
            if self.mode == "deepsets":
                self.model = _TorchDeepSets(
                    self.widths, activation, self.encoder_width,
                    activations=acts, encoder_activation=enc_act,
                )
            else:
                self.model = _TorchFlat(self.widths, activation, activations=acts)
            self.optimizer_name = "adam"
            self.lr = 1e-3
            self.weight_decay = 0.0
            self.optimizer = self._make_optimizer(self.optimizer_name, self.lr, self.weight_decay)

        @property
        def num_params(self) -> int:
            return int(sum(p.numel() for p in self.model.parameters()))

        def _make_optimizer(self, name: str, lr: float, weight_decay: float):
            if name == "adamw":
                return torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
            if name == "sgd":
                return torch.optim.SGD(self.model.parameters(), lr=lr, weight_decay=weight_decay)
            return torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)

        def set_optimizer(self, name: str) -> None:
            if name != self.optimizer_name:
                self.optimizer_name = name
                self.optimizer = self._make_optimizer(name, self.lr, self.weight_decay)

        def set_train_params(self, lr: float, weight_decay: float) -> None:
            self.lr = float(lr)
            self.weight_decay = float(weight_decay)
            for group in self.optimizer.param_groups:
                group["lr"] = self.lr
                group["weight_decay"] = self.weight_decay

        def _prepare(self, x: np.ndarray) -> "torch.Tensor":
            tensor = torch.from_numpy(np.asarray(x, dtype=np.float32))
            if self.mode == "deepsets":
                if tensor.shape[1] != self.n_points * 3:
                    raise ValueError(
                        f"DeepSets erwartet {self.n_points * 3} Inputs pro Beispiel, "
                        f"erhielt {tensor.shape[1]}"
                    )
                tensor = tensor.view(-1, self.n_points, 3)
            return tensor

        def export_arrays(self) -> list[np.ndarray]:
            arrays: list[np.ndarray] = []
            for name, param in self.model.named_parameters():
                value = param.detach().cpu().numpy()
                if name.endswith("weight"):
                    value = value.T
                arrays.append(value.astype(np.float32, copy=True))
            return arrays

        def import_arrays(self, arrays: list[np.ndarray]) -> None:
            named = list(self.model.named_parameters())
            if len(arrays) != len(named):
                raise ValueError(
                    f"Modell hat {len(named)} Parameter-Arrays, Datei enthält {len(arrays)}"
                )
            for (name, param), array in zip(named, arrays):
                array = np.asarray(array, dtype=np.float32)
                if name.endswith("weight"):
                    array = array.T
                if tuple(array.shape) != tuple(param.shape):
                    raise ValueError(f"Shape-Mismatch bei {name}: {array.shape} != {tuple(param.shape)}")
                param.data.copy_(torch.from_numpy(array))

        def predict(self, x: np.ndarray) -> np.ndarray:
            self.model.eval()
            with torch.no_grad():
                return self.model(self._prepare(x)).cpu().numpy()

        def eval_loss(self, x: np.ndarray, y: np.ndarray, kind: str) -> float:
            self.model.eval()
            with torch.no_grad():
                xb = self._prepare(x)
                yb = torch.from_numpy(np.asarray(y, dtype=np.float32))
                pred = self.model(xb)
                loss_fn = _torch_nn.SmoothL1Loss() if kind == "huber" else _torch_nn.MSELoss()
                return float(loss_fn(pred, yb).item())

        def train_batch(self, x: np.ndarray, y: np.ndarray, loss_kind: str, grad_clip: float) -> float:
            self.model.train()
            xb = self._prepare(x)
            yb = torch.from_numpy(np.asarray(y, dtype=np.float32))
            self.optimizer.zero_grad(set_to_none=True)
            pred = self.model(xb)
            loss_fn = _torch_nn.SmoothL1Loss() if loss_kind == "huber" else _torch_nn.MSELoss()
            loss = loss_fn(pred, yb)
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
            self.optimizer.step()
            return float(loss.item())


def make_model(arch: dict[str, Any], activation: str, seed: int) -> Any:
    if TORCH_AVAILABLE:
        return TorchModel(arch, activation, seed)
    acts = arch.get("activations")
    enc_act = arch.get("encoder_activation", activation)
    if arch["mode"] == "deepsets":
        return NumpyDeepSets(
            arch["widths"],
            activation,
            seed,
            int(arch["encoder_width"]),
            int(arch["n_points"]),
            activations=acts,
            encoder_activation=enc_act,
        )
    return NumpyFlat(arch["widths"], activation, seed, activations=acts)
