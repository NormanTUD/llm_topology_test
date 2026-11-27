"""Tiny dense-MLP trainer with a PyTorch backend and a NumPy fallback.

PyTorch is used whenever it is importable (recommended, glibc wheels).  On
musl/Alpine, where no PyTorch wheels exist, the NumPy backend keeps the app
fully functional.  Both expose the same duck-typed interface.
"""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np

try:  # pragma: no cover - depends on platform
    import torch
    from torch import nn as _torch_nn

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    TORCH_AVAILABLE = True
    BACKEND_NAME = "PyTorch · CPU"
except Exception:  # pragma: no cover - depends on platform
    torch = None  # type: ignore[assignment]
    _torch_nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False
    BACKEND_NAME = "NumPy · Autograd"


def estimate_params(widths: list[int]) -> int:
    return sum(widths[i] * widths[i + 1] + widths[i + 1] for i in range(len(widths) - 1))


def sample_architecture(
    net_cfg: Any, input_dim: int, output_dim: int, rng: np.random.Generator
) -> list[int]:
    if net_cfg.arch_mode == "manual":
        hidden = [int(w) for w in net_cfg.manual_widths]
    else:
        n_layers = int(rng.integers(net_cfg.layers_min, net_cfg.layers_max + 1))
        hidden = [
            int(rng.integers(net_cfg.width_min, net_cfg.width_max + 1))
            for _ in range(n_layers)
        ]
    return [int(input_dim), *hidden, int(output_dim)]


def _numpy_activation(name: str, x: np.ndarray) -> np.ndarray:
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


def _numpy_activation_grad(name: str, x: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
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


def _numpy_loss(pred: np.ndarray, target: np.ndarray, kind: str) -> tuple[float, np.ndarray]:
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


class NumpyModel:
    backend = "numpy"

    def __init__(self, widths: list[int], activation: str, seed: int):
        self.widths = [int(w) for w in widths]
        self.activation = activation
        self.rng = np.random.default_rng(seed)
        self.params: list[list[np.ndarray]] = []
        scale_kind = 2.0 if activation in ("relu", "leaky_relu", "gelu", "silu") else 1.0
        for fan_in, fan_out in zip(self.widths[:-1], self.widths[1:]):
            bound = math.sqrt(scale_kind / max(1, fan_in))
            w = self.rng.normal(0.0, bound, size=(fan_in, fan_out)).astype(np.float32)
            b = np.zeros(fan_out, dtype=np.float32)
            self.params.append([w, b])
        self.optimizer = "adam"
        self.lr = 1e-3
        self.weight_decay = 0.0
        self.t = 0
        self.m = [[np.zeros_like(w), np.zeros_like(b)] for w, b in self.params]
        self.v = [[np.zeros_like(w), np.zeros_like(b)] for w, b in self.params]

    @property
    def num_params(self) -> int:
        return int(sum(w.size + b.size for w, b in self.params))

    def set_optimizer(self, name: str) -> None:
        if name != self.optimizer:
            self.optimizer = name
            self.t = 0
            self.m = [[np.zeros_like(w), np.zeros_like(b)] for w, b in self.params]
            self.v = [[np.zeros_like(w), np.zeros_like(b)] for w, b in self.params]

    def set_train_params(self, lr: float, weight_decay: float) -> None:
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)

    def _forward(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        acts = [x]
        pres: list[np.ndarray] = []
        a = x
        last = len(self.params) - 1
        for idx, (w, b) in enumerate(self.params):
            z = a @ w + b
            pres.append(z)
            a = z if idx == last else _numpy_activation(self.activation, z)
            acts.append(a)
        return a, pres, acts

    def predict(self, x: np.ndarray) -> np.ndarray:
        out, _, _ = self._forward(np.asarray(x, dtype=np.float32))
        return out

    def eval_loss(self, x: np.ndarray, y: np.ndarray, kind: str) -> float:
        pred = self.predict(x)
        loss, _ = _numpy_loss(pred, np.asarray(y, dtype=np.float32), kind)
        return loss

    def train_batch(
        self,
        x: np.ndarray,
        y: np.ndarray,
        loss_kind: str,
        grad_clip: float,
    ) -> float:
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        pred, pres, acts = self._forward(x)
        loss, dA = _numpy_loss(pred, y, loss_kind)

        grads: list[list[np.ndarray]] = []
        dZ = dA
        for idx in range(len(self.params) - 1, -1, -1):
            w, _b = self.params[idx]
            dW = acts[idx].T @ dZ
            db = dZ.sum(axis=0)
            grads.append([dW.astype(np.float32), db.astype(np.float32)])
            if idx > 0:
                dA_prev = dZ @ w.T
                dZ = dA_prev * _numpy_activation_grad(self.activation, pres[idx - 1])
        grads.reverse()

        if grad_clip and grad_clip > 0:
            norm = math.sqrt(sum(float(np.sum(g * g)) for pair in grads for g in pair))
            if norm > grad_clip:
                scale = grad_clip / (norm + 1e-12)
                for pair in grads:
                    for g in pair:
                        g *= scale

        self.t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for param, grad, m_pair, v_pair in zip(self.params, grads, self.m, self.v):
            for p, g, m, v in zip(param, grad, m_pair, v_pair):
                if self.optimizer in ("adam", "adamw"):
                    m *= beta1
                    m += (1.0 - beta1) * g
                    v *= beta2
                    v += (1.0 - beta2) * g * g
                    mhat = m / (1.0 - beta1 ** self.t)
                    vhat = v / (1.0 - beta2 ** self.t)
                    p -= self.lr * mhat / (np.sqrt(vhat) + eps)
                    if self.optimizer == "adamw" and self.weight_decay:
                        p -= self.lr * self.weight_decay * p
                    elif self.optimizer == "adam" and self.weight_decay:
                        p -= self.lr * self.weight_decay * p
                else:
                    if self.weight_decay:
                        g = g + self.weight_decay * p
                    p -= self.lr * g
        return loss


if TORCH_AVAILABLE:  # pragma: no branch

    def _torch_activate(x: "torch.Tensor", name: str) -> "torch.Tensor":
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

    class _TorchMLP(_torch_nn.Module):
        def __init__(self, widths: list[int], activation: str):
            super().__init__()
            self.activation = activation
            self.layers = _torch_nn.ModuleList(
                [_torch_nn.Linear(widths[i], widths[i + 1]) for i in range(len(widths) - 1)]
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            last = len(self.layers) - 1
            for idx, layer in enumerate(self.layers):
                x = layer(x)
                if idx != last:
                    x = _torch_activate(x, self.activation)
            return x

    class TorchModel:
        backend = "torch"

        def __init__(self, widths: list[int], activation: str, seed: int):
            torch.manual_seed(seed)
            self.widths = [int(w) for w in widths]
            self.activation = activation
            self.model = _TorchMLP(self.widths, activation)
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

        def predict(self, x: np.ndarray) -> np.ndarray:
            self.model.eval()
            with torch.no_grad():
                tensor = torch.from_numpy(np.asarray(x, dtype=np.float32))
                return self.model(tensor).cpu().numpy()

        def eval_loss(self, x: np.ndarray, y: np.ndarray, kind: str) -> float:
            self.model.eval()
            with torch.no_grad():
                xb = torch.from_numpy(np.asarray(x, dtype=np.float32))
                yb = torch.from_numpy(np.asarray(y, dtype=np.float32))
                pred = self.model(xb)
                loss_fn = _torch_nn.SmoothL1Loss() if kind == "huber" else _torch_nn.MSELoss()
                return float(loss_fn(pred, yb).item())

        def train_batch(
            self, x: np.ndarray, y: np.ndarray, loss_kind: str, grad_clip: float
        ) -> float:
            self.model.train()
            xb = torch.from_numpy(np.asarray(x, dtype=np.float32))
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


def make_model(widths: list[int], activation: str, seed: int) -> Any:
    if TORCH_AVAILABLE:
        return TorchModel(widths, activation, seed)
    return NumpyModel(widths, activation, seed)
