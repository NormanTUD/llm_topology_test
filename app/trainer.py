from __future__ import annotations

import io
import json
import threading
import time
from collections import deque
from typing import Any, Callable

import numpy as np

from .analysis import (
    ActivationModel,
    _align_coords,
    _cka_matrix,
    _circuits,
    _intrinsic,
    _knn_cv,
    _neuron_atlas,
    _pca3,
    _ridge_cv,
    _tda,
)
from .config import AppConfig, DataConfig
from .nn import BACKEND_NAME, TORCH_AVAILABLE, make_model, sample_architecture
from .shapes import generate_sample


class TrainingSession:
    """Threaded live training session with a JSON-friendly snapshot stream."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._emit_cb: Callable[[dict[str, Any]], None] | None = None

        self.config = AppConfig()
        self.model: Any | None = None
        self.arch: dict[str, Any] | None = None
        self.step = 0
        self.running = False
        self.needs_restart = False
        self.error: str | None = None

        self.train_loss: float | None = None
        self.val_loss: float | None = None
        self.best_val: float | None = None
        self.mae = np.zeros(3, dtype=np.float64)
        self.exact = 0.0
        self.sps = 0.0

        self.history: deque[tuple[int, float, float | None, float, float]] = deque(maxlen=12000)
        self._last_sent_step = -1
        self._reset_flag = False
        self._config_rev = 0
        self._data_rev = 0
        self._sample_id = 0

        self._val_x: np.ndarray | None = None
        self._val_y: np.ndarray | None = None
        self._val_dirty = True

        self._rng = np.random.default_rng(self.config.data.seed)
        self._step_times: deque[float] = deque(maxlen=128)
        self._last_emit = 0.0

        self._sample = generate_sample(
            self.config.data, np.random.default_rng(self.config.data.seed + 17), augment=True
        )
        self._sample_pred: np.ndarray | None = None
        self._starting = False
        self._startup_finished = False
        self._stage_key: str | None = None
        self._stage: str | None = None
        self._dataset_samples: list[dict[str, Any]] = []
        self._dataset_x: np.ndarray | None = None
        self._dataset_y: np.ndarray | None = None
        self._dataset_pred: np.ndarray | None = None
        self._dataset_active: list[int] = []
        self._dataset_rev = -1
        self._confusion: dict[str, Any] | None = None
        self._perm: np.ndarray | None = None
        self._cursor = 0
        self._epoch = 0
        self._analysis_cache: dict[tuple, dict[str, Any]] = {}
        self._mechanism_cache: dict[tuple, dict[str, Any]] = {}

    # ------------------------------------------------------------------ setup
    def set_emit(self, callback: Callable[[dict[str, Any]], None]) -> None:
        self._emit_cb = callback

    def shutdown(self) -> None:
        self._stop.set()
        self._wake.set()

    @staticmethod
    def _cache_put(cache: dict[tuple, dict[str, Any]], key: tuple, value: dict[str, Any], limit: int = 32) -> None:
        cache[key] = value
        if len(cache) > limit:
            cache.pop(next(iter(cache)), None)

    def _clear_analysis_cache(self) -> None:
        self._analysis_cache.clear()
        self._mechanism_cache.clear()

    def _ensure_thread(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, name="topo-trainer", daemon=True)
            self._thread.start()

    # ----------------------------------------------------------------- events
    def start(self) -> dict[str, Any]:
        with self._lock:
            if self.running:
                return self._payload("delta")
            self.error = None
            self._startup("model", "Modell wird vorbereitet …")
            rebuilt = False
            if self.model is None or self.needs_restart:
                self._startup("model", "Modell wird gebaut …")
                try:
                    self._build_model_locked()
                    rebuilt = True
                except Exception as exc:  # pragma: no cover - defensive
                    self.error = f"Modell konnte nicht gebaut werden: {exc}"
                    self.running = False
                    self._finish_startup()
                    self._wake.set()
                    return self._payload("delta")
            cfg = self.config
            self._startup("dataset", "Initialisiere Replay-Buffer …")
            if rebuilt or self._sample is None:
                self._sample = generate_sample(cfg.data, self._rng, augment=True)
                self._sample_pred = None
                self._sample_id += 1
            self._startup(
                "val",
                f"Erzeuge Validierungsset ({cfg.train.val_size} Beispiele) …",
            )
            try:
                self._ensure_val(cfg)
            except Exception:
                pass

            self._startup("train", "Training startet …")
            self._perm = None
            self._cursor = 0
            self._epoch = 0
            self.running = True
            self._last_emit = 0.0
            if rebuilt:
                self._reset_flag = True
            self._finish_startup()
        self._ensure_thread()
        self._wake.set()
        payload = self._payload("delta")
        self._emit(payload)
        return payload

    def pause(self) -> dict[str, Any]:
        # Set the flag immediately, without waiting for a possibly long model
        # step or dataset generation to release the lock.
        self.running = False
        self.sps = 0.0
        self._wake.set()
        acquired = self._lock.acquire(timeout=0.05)
        if not acquired:
            return {"type": "ack", "status": "paused", "running": False}
        try:
            # A pause can land between "batch built" and "predictions refreshed".
            # Refresh once so the analysis page never opens with empty preds.
            self._refresh_dataset_predictions_locked()
            payload = self._payload("delta")
        finally:
            self._lock.release()
        self._emit(payload)
        return payload

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._startup("model", "Modell wird gebaut …")
            self.running = False
            self.model = None
            self.arch = None
            self.needs_restart = False
            self.error = None
            self.step = 0
            self.train_loss = None
            self.val_loss = None
            self.best_val = None
            self.mae = np.zeros(3, dtype=np.float64)
            self.exact = 0.0
            self.sps = 0.0
            self.history.clear()
            self._last_sent_step = -1
            self._val_x = None
            self._val_y = None
            self._val_dirty = True
            self._rng = np.random.default_rng(self.config.data.seed)
            self._clear_dataset_locked()
            try:
                self._build_model_locked()
            except Exception as exc:  # pragma: no cover - defensive
                self.error = f"Modell konnte nicht gebaut werden: {exc}"
                self.model = None
            self._startup("dataset", "Initialisiere Replay-Buffer …")
            self._sample = generate_sample(
                self.config.data,
                np.random.default_rng(self.config.data.seed + 101),
                augment=True,
            )
            self._sample_pred = None
            self._sample_id += 1
            self._reset_flag = True
            self._finish_startup()
        payload = self._payload("delta")
        self._emit(payload)
        return payload

    def preview(self) -> dict[str, Any]:
        with self._lock:
            cfg = self.config
            model = None if self.needs_restart else self.model
        rng = np.random.default_rng(int(time.time_ns() & 0x7FFFFFFF))
        sample = generate_sample(cfg.data, rng, augment=True)
        pred = None
        if model is not None:
            with self._lock:
                if self.model is model and not self.needs_restart:
                    try:
                        pred = model.predict(sample["points"].reshape(1, -1))[0]
                    except Exception:
                        pred = None
        with self._lock:
            self._sample = sample
            self._sample_pred = pred
            self._sample_id += 1
        payload = self._payload("delta")
        self._emit(payload)
        return payload

    def generate_samples(
        self,
        data: DataConfig,
        count: int = 5,
        seed: int = 12345,
        augment: bool = True,
    ) -> dict[str, Any]:
        count = int(np.clip(count, 1, 32))
        rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
        samples: list[dict[str, Any]] = []
        for idx in range(count):
            try:
                sample = generate_sample(data, rng, augment=augment)
            except Exception as exc:
                raise ValueError(
                    f"Beispiel {idx + 1}/{count} konnte nicht erzeugt werden: {exc}"
                ) from exc
            public = self._public_sample(sample, None, f"gen:{idx}", max_points=128)
            if public is not None:
                samples.append(public)
        return {"samples": samples, "count": len(samples)}

    def apply_config(self, cfg: AppConfig) -> dict[str, Any]:
        with self._lock:
            old = self.config
            arch_changed = old.data.n_points != cfg.data.n_points or old.net != cfg.net
            buffer_keys = {"dataset_size", "new_ratio"}
            distribution_changed = (
                old.data.model_dump(exclude=buffer_keys)
                != cfg.data.model_dump(exclude=buffer_keys)
            )
            buffer_config_changed = (
                old.data.dataset_size != cfg.data.dataset_size
                or old.data.new_ratio != cfg.data.new_ratio
            )
            val_config_changed = (
                old.train.val_size != cfg.train.val_size
                or old.train.val_augment != cfg.train.val_augment
            )
            self.config = cfg
            self._config_rev += 1
            if distribution_changed or arch_changed:
                self._clear_dataset_locked()
            elif buffer_config_changed and self._dataset_samples:
                if len(self._dataset_samples) > int(cfg.data.dataset_size):
                    del self._dataset_samples[: len(self._dataset_samples) - int(cfg.data.dataset_size)]
                self._buffer_arrays_locked()
                self._refresh_dataset_predictions_locked()
            if distribution_changed or val_config_changed:
                self._data_rev += 1
                self._val_dirty = True
                if old.data.seed != cfg.data.seed:
                    self._rng = np.random.default_rng(cfg.data.seed)
            if self.model is not None:
                try:
                    self.model.set_optimizer(cfg.train.optimizer)
                    self.model.set_train_params(cfg.train.lr, cfg.train.weight_decay)
                except Exception:
                    pass
            if arch_changed and self.model is not None:
                self.needs_restart = True
                if self.running:
                    self.running = False
            idle = not self.running
        if idle:
            self._refresh_preview()
        payload = self._payload("delta")
        self._emit(payload)
        return payload

    # --------------------------------------------------------------- machinery
    def _build_model_locked(self) -> None:
        cfg = self.config
        rng = np.random.default_rng((cfg.data.seed + 0x5EED) & 0x7FFFFFFF)
        arch_spec = sample_architecture(cfg.net, cfg.input_dim, cfg.output_dim, rng)
        seed = int(rng.integers(0, 2**31 - 1))
        model = make_model(arch_spec, cfg.net.activation, seed)
        model.set_optimizer(cfg.train.optimizer)
        model.set_train_params(cfg.train.lr, cfg.train.weight_decay)
        self.model = model
        self._clear_analysis_cache()
        self.arch = {
            "mode": arch_spec["mode"],
            "widths": [int(w) for w in arch_spec["widths"]],
            "encoder_width": int(arch_spec["encoder_width"]),
            "n_points": int(arch_spec["n_points"]),
            "activation": cfg.net.activation,
            "encoder_activation": arch_spec.get("encoder_activation", cfg.net.activation),
            "activations": arch_spec.get("activations", []),
            "params": int(model.num_params),
            "backend": "PyTorch" if TORCH_AVAILABLE else "NumPy",
        }
        self.step = 0
        self.train_loss = None
        self.val_loss = None
        self.best_val = None
        self.mae = np.zeros(3, dtype=np.float64)
        self.exact = 0.0
        self.sps = 0.0
        self.history.clear()
        self._last_sent_step = -1
        self._reset_flag = True
        self._val_x = None
        self._val_y = None
        self._val_dirty = True
        self._step_times.clear()
        self.needs_restart = False
        self._sample_pred = None
        self._sample_id += 1
        self._clear_dataset_locked()

    def _refresh_preview(self) -> None:
        with self._lock:
            cfg = self.config
            model = None if self.needs_restart else self.model
        sample = generate_sample(
            cfg.data, np.random.default_rng(int(time.time_ns() & 0x7FFFFFFF)), augment=True
        )
        pred = None
        if model is not None:
            with self._lock:
                if self.model is model and not self.needs_restart:
                    try:
                        pred = model.predict(sample["points"].reshape(1, -1))[0]
                    except Exception:
                        pred = None
        with self._lock:
            self._sample = sample
            self._sample_pred = pred
            self._sample_id += 1

    # ------------------------------------------------------------- dataset
    def _clear_dataset_locked(self) -> None:
        self._dataset_samples = []
        self._dataset_x = None
        self._dataset_y = None
        self._dataset_pred = None
        self._dataset_active = []
        self._dataset_rev = -1
        self._confusion = None
        self._perm = None
        self._cursor = 0
        self._epoch = 0

    def _compute_confusion_locked(self) -> None:
        if self._dataset_pred is None or self._dataset_y is None:
            self._confusion = None
            return
        n = min(len(self._dataset_pred), len(self._dataset_y))
        if n <= 0:
            self._confusion = None
            return
        true = np.asarray(self._dataset_y[:n], dtype=np.float64)
        pred = np.maximum(np.floor(np.asarray(self._dataset_pred[:n], dtype=np.float64) + 0.5), 0.0)
        limit = int(min(12, max(3, int(true.max()), int(pred.max()))))
        labels = list(range(limit + 1))
        matrices = []
        correct = []
        clipped = False
        for dim in range(3):
            matrix = np.zeros((limit + 1, limit + 1), dtype=np.int64)
            t = true[:, dim].astype(int)
            p = pred[:, dim].astype(int)
            clipped = clipped or bool(np.any(t > limit) or np.any(p > limit))
            t = np.clip(t, 0, limit)
            p = np.clip(p, 0, limit)
            for tv, pv in zip(t, p):
                matrix[int(tv), int(pv)] += 1
            matrices.append(matrix.tolist())
            correct.append(int(np.trace(matrix)))
        overall_true = np.concatenate([np.clip(true[:, d].astype(int), 0, limit) for d in range(3)])
        overall_pred = np.concatenate([np.clip(pred[:, d].astype(int), 0, limit) for d in range(3)])
        overall = np.zeros((limit + 1, limit + 1), dtype=np.int64)
        for tv, pv in zip(overall_true, overall_pred):
            overall[int(tv), int(pv)] += 1
        self._confusion = {
            "labels": labels,
            "matrices": matrices,
            "correct": correct,
            "total": int(n),
            "exact_correct": int(np.sum(np.all(pred == true, axis=1))),
            "exact_total": int(n),
            "clipped": clipped,
            "overall": {
                "labels": labels,
                "matrix": overall.tolist(),
                "correct": int(np.trace(overall)),
                "total": int(len(overall_true)),
            },
        }

    def _refresh_dataset_predictions_locked(self) -> None:
        if self._dataset_x is None or self.model is None or self.needs_restart:
            self._dataset_pred = None
            self._confusion = None
            return
        display = min(len(self._dataset_samples), 256)
        if display <= 0:
            self._dataset_pred = None
            self._confusion = None
            return
        try:
            self._dataset_pred = self.model.predict(self._dataset_x[:display])
        except Exception:
            self._dataset_pred = None
        self._compute_confusion_locked()

    def _buffer_arrays_locked(self) -> None:
        if not self._dataset_samples:
            self._dataset_x = None
            self._dataset_y = None
            return
        self._dataset_x = np.stack(
            [sample["points"].reshape(-1) for sample in self._dataset_samples]
        ).astype(np.float32)
        self._dataset_y = np.stack(
            [sample["betti"] for sample in self._dataset_samples]
        ).astype(np.float32)

    def _seed_buffer_locked(self, cfg: AppConfig, count: int) -> None:
        size = max(1, min(int(count), int(cfg.data.dataset_size)))
        rng = np.random.default_rng((cfg.data.seed + 24680) & 0x7FFFFFFF)
        samples = [
            generate_sample(cfg.data, rng, augment=True) for _ in range(size)
        ]
        self._dataset_samples = samples
        self._dataset_active = []
        self._dataset_rev = self._data_rev
        self._buffer_arrays_locked()
        self._refresh_dataset_predictions_locked()

    def _build_replay_batch_locked(
        self, cfg: AppConfig
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[int]]:
        """Mix fresh samples with random replay samples from the buffer."""
        batch_size = max(1, int(cfg.train.batch_size))
        buffer_max = max(1, int(cfg.data.dataset_size))
        new_ratio = float(np.clip(cfg.data.new_ratio, 0.0, 1.0))
        total = len(self._dataset_samples)
        new_target = int(round(batch_size * new_ratio))
        if total == 0:
            new_target = batch_size
        new_target = int(np.clip(new_target, 0, batch_size))
        old_target = min(batch_size - new_target, total)
        new_target = batch_size - old_target
        if old_target > 0 and total > 0:
            old_indices = self._rng.choice(total, size=old_target, replace=False).astype(int).tolist()
        else:
            old_indices = []
        old_samples = [self._dataset_samples[idx] for idx in old_indices]
        # Replay refresh: every time new data is created, randomly replace a
        # small fraction of the stored examples with fresh ones.
        if total > 0 and cfg.data.refresh_rate > 0:
            replace_count = int(np.sum(self._rng.random(total) < cfg.data.refresh_rate))
            replace_indices = (
                self._rng.choice(total, size=replace_count, replace=False).astype(int).tolist()
                if replace_count > 0 else []
            )
            for idx in replace_indices:
                self._dataset_samples[idx] = generate_sample(cfg.data, self._rng, augment=True)
        new_samples = [
            generate_sample(cfg.data, self._rng, augment=True)
            for _ in range(new_target)
        ]
        self._dataset_samples.extend(new_samples)
        if len(self._dataset_samples) > buffer_max:
            del self._dataset_samples[: len(self._dataset_samples) - buffer_max]
        self._buffer_arrays_locked()
        self._dataset_rev = self._data_rev
        active_ids = {id(sample) for sample in old_samples + new_samples}
        self._dataset_active = [
            idx
            for idx, sample in enumerate(self._dataset_samples)
            if id(sample) in active_ids
        ]
        batch_samples = old_samples + new_samples
        x = np.stack(
            [sample["points"].reshape(-1) for sample in batch_samples]
        ).astype(np.float32)
        y = np.stack([sample["betti"] for sample in batch_samples]).astype(np.float32)
        self._dataset_pred = None
        self._confusion = None
        return x, y, batch_samples, self._dataset_active

    # --------------------------------------------------------------- startup
    def _startup(self, key: str, text: str) -> None:
        self._starting = True
        self._startup_finished = False
        self._stage_key = key
        self._stage = text
        self._emit(self._payload("none"))

    def _finish_startup(self) -> None:
        self._starting = False
        self._startup_finished = True
        self._stage_key = None
        self._stage = None

    def _ensure_val(self, cfg: AppConfig) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            if not self._val_dirty and self._val_x is not None and self._val_y is not None:
                return self._val_x, self._val_y
            rev = self._data_rev
        rng = np.random.default_rng((cfg.data.seed + 99991) & 0x7FFFFFFF)
        x = np.empty((cfg.train.val_size, cfg.input_dim), dtype=np.float32)
        y = np.empty((cfg.train.val_size, cfg.output_dim), dtype=np.float32)
        for idx in range(cfg.train.val_size):
            sample = generate_sample(cfg.data, rng, augment=cfg.train.val_augment)
            x[idx] = sample["points"].reshape(-1)
            y[idx] = sample["betti"]
        with self._lock:
            if self._data_rev == rev:
                self._val_x = x
                self._val_y = y
                self._val_dirty = False
        return x, y

    def _loop(self) -> None:
        while not self._stop.is_set():
            if not self.running:
                self._wake.wait(0.25)
                self._wake.clear()
                continue
            try:
                began = time.perf_counter()
                self._train_step()
                with self._lock:
                    paused_now = not self.running
                if paused_now:
                    self._emit(self._payload("delta"))
                    continue
                elapsed = time.perf_counter() - began
                with self._lock:
                    limit = self.config.train.steps_per_sec
                if limit > 0:
                    target = 1.0 / limit
                    deadline = time.perf_counter() + max(0.0, target - elapsed)
                    while self.running:
                        remaining = deadline - time.perf_counter()
                        if remaining <= 0:
                            break
                        time.sleep(min(0.02, remaining))
                now = time.perf_counter()
                due = False
                with self._lock:
                    due = self.running and now - self._last_emit >= 0.40
                if due:
                    self._emit(self._payload("delta"))
                    with self._lock:
                        self._last_emit = time.perf_counter()
            except Exception as exc:  # pragma: no cover - defensive
                with self._lock:
                    self.error = f"Trainingsfehler: {exc}"
                    self.running = False
                    self.sps = 0.0
                self._emit(self._payload("delta"))
                time.sleep(0.4)

    def _train_step(self) -> None:
        with self._lock:
            if not self.running or self.model is None or self.needs_restart:
                return
            cfg = self.config
            n_points = cfg.data.n_points
            x, y, samples, indices = self._build_replay_batch_locked(cfg)
            if not samples:
                return
            self._dataset_active = indices
        val_x, val_y = self._ensure_val(cfg)

        with self._lock:
            if (
                not self.running
                or self.model is None
                or self.needs_restart
                or self.config.data.n_points != n_points
                or self._dataset_rev != self._data_rev
            ):
                return
            loss = self.model.train_batch(x, y, cfg.train.loss, cfg.train.grad_clip)
            if not self.running:
                return
            if not np.isfinite(loss):
                raise RuntimeError(
                    "Loss ist nicht endlich (NaN/Inf). Learning Rate senken oder Reset."
                )
            self.step += 1
            self.train_loss = float(loss)
            self._sample = samples[0]
            self._sample_id += 1

            pred = self.model.predict(x)
            diff = pred - y
            self.mae = np.mean(np.abs(diff), axis=0)
            rounded = np.maximum(np.floor(pred + 0.5), 0.0)
            self.exact = float(np.mean(np.all(rounded == y, axis=1)))
            self._sample_pred = pred[0].copy()
            self._dataset_active = indices
            self._refresh_dataset_predictions_locked()

            val_entry = None
            if self.step % cfg.train.val_every == 0:
                self.val_loss = float(self.model.eval_loss(val_x, val_y, cfg.train.loss))
                val_entry = self.val_loss
                if self.best_val is None or self.val_loss < self.best_val:
                    self.best_val = self.val_loss

            self.history.append(
                (
                    int(self.step),
                    float(self.train_loss),
                    None if val_entry is None else float(val_entry),
                    float(np.mean(self.mae)),
                    float(self.exact),
                )
            )
            now = time.perf_counter()
            self._step_times.append(now)
            cutoff = now - 2.0
            while self._step_times and self._step_times[0] < cutoff:
                self._step_times.popleft()
            if len(self._step_times) >= 2:
                span = max(self._step_times[-1] - self._step_times[0], 1e-6)
                self.sps = float((len(self._step_times) - 1) / span)
            else:
                self.sps = 0.0

    # --------------------------------------------------------------- snapshots
    def _emit(self, payload: dict[str, Any]) -> None:
        cb = self._emit_cb
        if cb is not None:
            try:
                cb(payload)
            except Exception:
                pass

    def _public_sample(
        self,
        sample: dict[str, Any] | None,
        pred: np.ndarray | None,
        sample_id: int | str,
        max_points: int | None = None,
        force_pred: bool = False,
    ) -> dict[str, Any] | None:
        if sample is None:
            return None
        points = sample["points"]
        labels = sample["labels"]
        source_points = int(len(points))
        if max_points is not None and len(points) > max_points:
            idx = np.linspace(0, len(points) - 1, int(max_points)).astype(int)
            points = points[idx]
            labels = labels[idx]
        pred_list = None
        rounded_list = None
        if pred is not None and (force_pred or not self.needs_restart) and np.all(np.isfinite(pred)):
            pred_list = [round(float(v), 4) for v in pred]
            rounded_list = [int(max(0.0, np.floor(float(v) + 0.5))) for v in pred]
        uid = sample.get("uid")
        if uid is None:
            uid = f"slot:{sample_id}"
        return {
            "id": sample_id,
            "uid": uid,
            "points": [round(float(v), 4) for v in points.reshape(-1)],
            "labels": labels.astype(int).tolist(),
            "source_points": source_points,
            "composition": sample["composition"],
            "betti": [int(v) for v in sample["betti"]],
            "pred": pred_list,
            "pred_rounded": rounded_list,
            "instances": int(sample["instances"]),
        }

    def _public_dataset(self) -> list[dict[str, Any]]:
        if not self._dataset_samples:
            return []
        items = self._dataset_samples[:256]
        per_points = max(32, min(64, 18000 // max(1, len(items))))
        active = set(self._dataset_active)
        out: list[dict[str, Any]] = []
        for idx, sample in enumerate(items):
            pred = None
            if self._dataset_pred is not None and idx < len(self._dataset_pred):
                pred = self._dataset_pred[idx]
            public = self._public_sample(
                sample, pred, f"ds:{idx}", max_points=per_points
            )
            if public is not None:
                public["slot"] = idx
                public["active"] = idx in active
                out.append(public)
        return out

    # --------------------------------------------------------------- analysis
    def model_summary(self) -> dict[str, Any]:
        with self._lock:
            if self.model is None:
                raise ValueError("Kein Modell geladen - bitte erst trainieren oder laden.")
            arch = dict(self.arch or {})
            cfg = self.config.model_copy(deep=True)
            arrays = self.model.export_arrays()
            step = int(self.step)
            params_total = int(getattr(self.model, "num_params", 0))
        mode = str(arch.get("mode", cfg.net.encoder))
        widths = [int(w) for w in arch.get("widths", [])]
        rows: list[dict[str, Any]] = []
        pos = 0
        if mode == "deepsets":
            enc = int(arch.get("encoder_width", cfg.net.encoder_width))
            enc_act = str(arch.get("encoder_activation", cfg.net.activation))
            for idx in range(2):
                w = np.asarray(arrays[pos])
                b = np.asarray(arrays[pos + 1])
                pos += 2
                rows.append({
                    "id": f"enc{idx + 1}",
                    "label": f"Encoder {idx + 1}" + (" · pro Punkt" if idx == 0 else " · pro Punkt"),
                    "stage": "encoder",
                    "input_dim": int(w.shape[0]),
                    "output_dim": int(w.shape[1]),
                    "activation": enc_act,
                    "params": int(w.size + b.size),
                    "weight_shape": [int(w.shape[0]), int(w.shape[1])],
                    "weight_norm": float(np.linalg.norm(w)),
                    "bias_norm": float(np.linalg.norm(b)),
                    "max_abs_weight": float(np.max(np.abs(w))) if w.size else 0.0,
                })
            head_widths = widths
        else:
            head_widths = widths
        head_acts = [str(a) for a in arch.get("activations", [])]
        for idx in range(len(head_widths) - 1):
            w = np.asarray(arrays[pos])
            b = np.asarray(arrays[pos + 1])
            pos += 2
            is_output = idx == len(head_widths) - 2
            rows.append({
                "id": "out" if is_output else f"head{idx}",
                "label": "Betti-Output" if is_output else f"Head {idx + 1}",
                "stage": "output" if is_output else "head",
                "input_dim": int(w.shape[0]),
                "output_dim": int(w.shape[1]),
                "activation": "linear" if is_output else (head_acts[idx] if idx < len(head_acts) else cfg.net.activation),
                "params": int(w.size + b.size),
                "weight_shape": [int(w.shape[0]), int(w.shape[1])],
                "weight_norm": float(np.linalg.norm(w)),
                "bias_norm": float(np.linalg.norm(b)),
                "max_abs_weight": float(np.max(np.abs(w))) if w.size else 0.0,
            })
        for row in rows:
            row["param_share"] = float(row["params"] / params_total) if params_total else 0.0
        return {
            "ok": True,
            "backend": BACKEND_NAME,
            "mode": mode,
            "encoder": cfg.net.encoder,
            "encoder_width": int(arch.get("encoder_width", cfg.net.encoder_width)),
            "n_points": int(arch.get("n_points", cfg.data.n_points)),
            "input_dim": int(cfg.input_dim),
            "output_dim": int(cfg.output_dim),
            "activation": cfg.net.activation,
            "layer_count": len(rows),
            "rows": rows,
            "total_params": params_total,
            "optimizer": cfg.train.optimizer,
            "lr": float(cfg.train.lr),
            "weight_decay": float(cfg.train.weight_decay),
            "step": step,
        }

    def analyze(
        self,
        sample_index: int = 0,
        layer_id: str | None = None,
        source: str = "examples",
        epsilon: float | None = None,
        maxdim: int = 1,
        output_index: int = 0,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        with self._lock:
            if self.model is None:
                raise ValueError("Kein Modell geladen - bitte erst trainieren oder laden.")
            if not self._dataset_samples:
                raise ValueError(
                    "Noch keine Beispiele im Replay-Buffer – bitte Training starten."
                )
            cache_key = (
                id(self.model), int(self.step), int(self._dataset_rev),
                int(self._config_rev), None if self._dataset_pred is None else id(self._dataset_pred),
                int(sample_index), layer_id, source,
                None if epsilon is None else round(float(epsilon), 8),
                int(maxdim), int(output_index),
            )
            cached = self._analysis_cache.get(cache_key)
            if cached is not None:
                return {**cached, "cached": True, "compute_ms": 0.0}
            arch = dict(self.arch or {})
            activation = self.config.net.activation
            arrays = self.model.export_arrays()
            index = int(np.clip(sample_index, 0, len(self._dataset_samples) - 1))
            sample = self._dataset_samples[index]
            sample_x = self._dataset_x[index : index + 1].copy()
            count = min(len(self._dataset_samples), 200)
            examples_x = self._dataset_x[:count].copy()
            dataset_pred = None
            if self._dataset_pred is not None and index < len(self._dataset_pred):
                dataset_pred = self._dataset_pred[index].copy()
            step = int(self.step)
            epoch = int(self._epoch)
            example_targets = self._dataset_y[:count].tolist()
            example_compositions = [
                sample["composition"] for sample in self._dataset_samples[:count]
            ]
            example_preds = (
                self._dataset_pred[:count].tolist()
                if self._dataset_pred is not None
                else None
            )
        model = ActivationModel(arch, activation, arrays)
        catalog = model.catalog()
        allowed = [item for item in catalog if item["source"] == source]
        if not allowed:
            source = "examples"
            allowed = [item for item in catalog if item["source"] == "examples"]
        ids = {item["id"] for item in allowed}
        if layer_id not in ids:
            if source == "points":
                layer_id = "enc2" if model.mode == "deepsets" else "input"
            else:
                layer_id = "pool" if model.mode == "deepsets" else "out"
        if layer_id not in ids:
            layer_id = allowed[0]["id"]
        xs = sample_x if source == "points" else examples_x
        points = np.asarray(model.representations(layer_id, xs, source), dtype=np.float32)
        pca = _pca3(points)
        if source == "points" and layer_id == "input" and points.ndim == 2 and points.shape[1] == 3:
            pca = {
                "coords": points.astype(np.float64).tolist(),
                "explained": [0.0, 0.0, 0.0],
                "center": points.mean(axis=0, dtype=np.float64).tolist(),
                "raw": True,
            }
        tda = _tda(points, epsilon, int(np.clip(maxdim, 0, 2)))
        gradient = model.input_gradient(sample_x, int(np.clip(output_index, 0, 2)))
        importance = np.linalg.norm(gradient, axis=1)
        prediction = dataset_pred
        if prediction is None:
            try:
                prediction = model.representations("out", sample_x, "examples")[0]
            except Exception:
                prediction = None
        stats = {
            "shape": [int(points.shape[0]), int(points.shape[1])],
            "mean": float(np.mean(points)),
            "std": float(np.std(points)),
            "norm": float(np.linalg.norm(points)),
            "n_points": int(points.shape[0]),
            "dim": int(points.shape[1]),
        }
        result = {
            "ok": True,
            "source": source,
            "layer_id": layer_id,
            "layer_catalog": catalog,
            "pca": pca,
            "tda": tda,
            "stats": stats,
            "formulas": model.formulas(layer_id),
            "input_points": sample["points"].round(4).tolist(),
            "input_labels": sample["labels"].astype(int).tolist(),
            "saliency": {
                "output_index": int(output_index),
                "importance": importance.round(5).tolist(),
                "vectors": gradient.round(5).tolist(),
                "max_importance": float(importance.max()) if len(importance) else 0.0,
            },
            "sample": {
                "index": index,
                "composition": sample["composition"],
                "betti": [int(v) for v in sample["betti"]],
                "pred": None if prediction is None else [float(v) for v in prediction],
                "pred_rounded": None if prediction is None else [int(max(0.0, np.floor(float(v) + 0.5))) for v in prediction],
            },
            "example_targets": example_targets,
            "example_compositions": example_compositions,
            "example_preds": example_preds,
            "step": step,
            "epoch": epoch,
            "activation": activation,
            "backend": BACKEND_NAME,
            "mode": model.mode,
        }
        result["cached"] = False
        result["compute_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
        with self._lock:
            self._cache_put(self._analysis_cache, cache_key, result)
        return result

    def analyze_mechanism(self, quality: str = "auto") -> dict[str, Any]:
        started = time.perf_counter()
        quality = quality if quality in ("fast", "deep") else ("fast" if self.running else "deep")
        with self._lock:
            if self.model is None:
                raise ValueError("Kein Modell geladen - bitte erst trainieren oder laden.")
            if not self._dataset_samples:
                raise ValueError(
                    "Noch keine Beispiele im Replay-Buffer – bitte Training starten."
                )
            count = min(len(self._dataset_samples), 80 if quality == "fast" else 200)
            folds = 3 if quality == "fast" else 5
            cache_key = (
                id(self.model), int(self.step), int(self._dataset_rev),
                int(self._config_rev), None if self._dataset_pred is None else id(self._dataset_pred),
                count, folds,
            )
            cached = self._mechanism_cache.get(cache_key)
            if cached is not None:
                return {**cached, "cached": True, "compute_ms": 0.0}
            arch = dict(self.arch or {})
            activation = self.config.net.activation
            arrays = self.model.export_arrays()
            examples_x = self._dataset_x[:count].copy()
            targets = self._dataset_y[:count].copy()
            compositions = [
                sample["composition"] for sample in self._dataset_samples[:count]
            ]
            predictions = (
                self._dataset_pred[:count].tolist()
                if self._dataset_pred is not None
                else None
            )
            step = int(self.step)
            epoch = int(self._epoch)
        model = ActivationModel(arch, activation, arrays)
        catalog = model.catalog()
        entries = []
        for item in catalog:
            if item["source"] != "examples":
                continue
            if item["id"] == "input_flat" and int(item["shape"][0]) > 2048:
                continue
            entries.append(item)
        if not entries:
            raise ValueError("Keine analysierbaren Layer gefunden.")
        rows = []
        matrices = []
        labels = []
        stage_for = lambda item: (
            "input" if item["id"] == "input_flat"
            else "encoder" if item["id"].startswith("enc")
            else "pool" if item["id"] == "pool"
            else "output" if item["id"] == "out"
            else "head"
        )
        for layer_index, item in enumerate(entries):
            matrix = np.asarray(
                model.representations(item["id"], examples_x, "examples")
            )
            if matrix.ndim == 1:
                matrix = matrix[:, None]
            probe = _ridge_cv(matrix, targets, folds=folds)
            knn = _knn_cv(matrix, targets)
            intrinsic = _intrinsic(matrix)
            rows.append(
                {
                    "id": item["id"],
                    "label": item["label"],
                    "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
                    "kind": item.get("kind"),
                    "stage": stage_for(item),
                    "layer_index": int(layer_index),
                    "activation": item.get("activation"),
                    "probe_mae": probe["mae"],
                    "probe_mae_mean": probe.get("mae_mean"),
                    "probe_r2": probe.get("r2"),
                    "probe_exact": probe.get("exact"),
                    "knn_mae": knn.get("mae_mean"),
                    "knn_exact": knn.get("exact"),
                    "participation": intrinsic["participation"],
                    "effective_rank": intrinsic["effective_rank"],
                    "explained": intrinsic["explained"],
                }
            )
            matrices.append(matrix)
            labels.append(item["label"])
        cka = _cka_matrix(matrices)
        journey = []
        previous_3d: np.ndarray | None = None
        for layer_index, (item, matrix) in enumerate(zip(entries, matrices)):
            projection = _pca3(matrix)
            coords_3d = np.asarray(projection["coords"], dtype=np.float64)[:, :3]
            if previous_3d is not None:
                coords_3d = _align_coords(previous_3d, coords_3d)
            previous_3d = coords_3d
            journey.append(
                {
                    "id": item["id"],
                    "label": item["label"],
                    "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
                    "stage": stage_for(item),
                    "layer_index": int(layer_index),
                    "coords": coords_3d[:, :2].tolist(),
                    "coords3": coords_3d.tolist(),
                    "explained": [float(v) for v in projection["explained"][:3]],
                }
            )
        best_by_dim = []
        dim_names = ["b₀", "b₁", "b₂"]
        for dim in range(3):
            choices = [
                (row["probe_mae"][dim], row)
                for row in rows
                if row["probe_mae"][dim] is not None
            ]
            if choices:
                best = min(choices, key=lambda pair: pair[0])
                best_by_dim.append(
                    {"dim": dim, "label": dim_names[dim], "layer": best[1]["label"], "mae": best[0]}
                )
        threshold = 0.30

        def first_separable(dim: int | None = None) -> dict[str, Any] | None:
            for candidate in rows:
                if dim is None:
                    value = candidate.get("probe_mae_mean")
                else:
                    values = candidate.get("probe_mae") or []
                    value = values[dim] if dim < len(values) else None
                if value is not None and float(value) <= threshold:
                    return {
                        "id": candidate["id"],
                        "label": candidate["label"],
                        "layer_index": candidate.get("layer_index"),
                        "mae": float(value),
                    }
            return None

        separable_from = {
            "threshold": threshold,
            "overall": first_separable(),
            "dims": [
                {
                    "dim": dim,
                    "dim_label": dim_names[dim],
                    **(first_separable(dim) or {"layer": None, "id": None, "mae": None, "layer_index": None}),
                }
                for dim in range(3)
            ],
        }
        with_mae = [row for row in rows if row.get("probe_mae_mean") is not None]
        best_row = min(with_mae, key=lambda row: row["probe_mae_mean"]) if with_mae else rows[-1]
        best_index = rows.index(best_row)
        atlas = _neuron_atlas(matrices[best_index], targets)
        circuits = _circuits(model, entries, matrices, targets)
        target_means = np.mean(targets, axis=0).tolist()
        output_row = next((row for row in rows if row["id"] == "out"), rows[-1])
        if predictions:
            pred_arr = np.asarray(predictions, dtype=np.float64)
            n_eval = min(len(pred_arr), len(targets))
            pred_arr = pred_arr[:n_eval]
            eval_targets = targets[:n_eval]
            rounded = np.maximum(np.floor(pred_arr + 0.5), 0.0)
            data_mae = float(np.mean(np.abs(pred_arr - eval_targets)))
            data_exact = float(np.mean(np.all(rounded == eval_targets, axis=1)))
        else:
            data_mae = None
            data_exact = None
        phase = (
            "solved" if data_exact is not None and data_exact >= 0.9
            else "fitting" if data_exact is not None and data_exact >= 0.35
            else "early"
        )
        probe_parts = [
            f"{item['label']}: CV-MAE {item['mae']:.3f}" for item in best_by_dim
        ]
        insight = (
            f"Lineare Probes zeigen: {'; '.join(probe_parts)}. "
            f"Die beste Gesamtrepräsentation ist {best_row['label']} "
            f"(CV-MAE {best_row['probe_mae_mean']:.3f}, kNN-MAE {best_row.get('knn_mae') or 0:.3f}). "
            f"Der Output erreicht CV-MAE {output_row['probe_mae_mean']:.3f}. "
            f"Effektive Dimension: {best_row['effective_rank']:.2f} von {best_row['shape'][1]}."
        )
        result = {
            "ok": True,
            "rows": rows,
            "cka": cka,
            "journey": journey,
            "layer_labels": labels,
            "best_by_dim": best_by_dim,
            "best_layer": best_row["label"],
            "best_layer_id": best_row["id"],
            "best_mae": best_row.get("probe_mae_mean"),
            "output_mae": output_row.get("probe_mae_mean"),
            "output_exact": output_row.get("probe_exact"),
            "data_mae": data_mae,
            "data_exact": data_exact,
            "phase": phase,
            "insight": insight,
            "atlas": atlas,
            "circuits": circuits,
            "separable_from": separable_from,
            "targets": targets.tolist(),
            "compositions": compositions,
            "predictions": predictions,
            "target_mean": target_means,
            "n": int(len(targets)),
            "n_layers": int(len(rows)),
            "quality": quality,
            "folds": int(folds),
            "step": step,
            "epoch": epoch,
            "mode": model.mode,
        }
        result["cached"] = False
        result["compute_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
        with self._lock:
            self._cache_put(self._mechanism_cache, cache_key, result, limit=8)
        return result

    def generate_test(
        self,
        data: DataConfig,
        count: int = 24,
        seed: int = 12345,
        augment: bool = True,
    ) -> dict[str, Any]:
        count = int(np.clip(count, 1, 128))
        with self._lock:
            if self.model is None:
                raise ValueError("Kein Modell geladen - bitte erst trainieren oder laden.")
            model = self.model
            step = int(self.step)
            arch = dict(self.arch or {})
        model_n = int(arch.get("n_points") or self.config.data.n_points)
        if int(data.n_points) != model_n:
            data = data.model_copy(deep=True)
            data.n_points = model_n
            try:
                data = DataConfig.model_validate(data.model_dump())
            except Exception as exc:
                raise ValueError(
                    f"Test-Komposition passt nicht zu N={model_n}: {exc}"
                ) from exc
        rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
        samples: list[dict[str, Any]] = []
        x = np.empty((count, data.n_points * 3), dtype=np.float32)
        y = np.empty((count, 3), dtype=np.float32)
        for idx in range(count):
            try:
                sample = generate_sample(data, rng, augment=augment)
            except Exception as exc:
                raise ValueError(
                    f"Testdaten konnten nicht erzeugt werden "
                    f"(Beispiel {idx + 1}/{count}): {exc}"
                ) from exc
            samples.append(sample)
            x[idx] = sample["points"].reshape(-1)
            y[idx] = sample["betti"]
        with self._lock:
            if self.model is None:
                raise ValueError("Kein Modell geladen.")
            pred = self.model.predict(x)
        shown = min(count, 128)
        examples = []
        for idx in range(shown):
            public = self._public_sample(
                samples[idx], pred[idx], f"test:{idx}", max_points=128, force_pred=True
            )
            if public is not None:
                public["slot"] = idx
                examples.append(public)
        pred_int = np.maximum(np.floor(pred + 0.5), 0.0)
        limit = int(min(12, max(3, int(y.max()), int(pred_int.max()))))
        labels = list(range(limit + 1))
        matrices = []
        for dim in range(3):
            matrix = np.zeros((limit + 1, limit + 1), dtype=np.int64)
            t = np.clip(y[:, dim].astype(int), 0, limit)
            p = np.clip(pred_int[:, dim].astype(int), 0, limit)
            for tv, pv in zip(t, p):
                matrix[int(tv), int(pv)] += 1
            matrices.append(matrix.tolist())
        overall = np.zeros((limit + 1, limit + 1), dtype=np.int64)
        for dim in range(3):
            for tv, pv in zip(np.clip(y[:, dim].astype(int), 0, limit), np.clip(pred_int[:, dim].astype(int), 0, limit)):
                overall[int(tv), int(pv)] += 1
        mae = np.mean(np.abs(pred - y), axis=0)
        return {
            "ok": True,
            "count": count,
            "shown": len(examples),
            "seed": int(seed),
            "augment": bool(augment),
            "n_points": model_n,
            "examples": examples,
            "metrics": {
                "mae": [float(v) for v in mae],
                "exact": float(np.mean(np.all(pred_int == y, axis=1))),
                "step": step,
            },
            "confusion": {
                "labels": labels,
                "matrices": matrices,
                "correct": [int(np.trace(np.asarray(m).reshape(limit + 1, limit + 1))) for m in matrices],
                "total": int(count),
                "exact_correct": int(np.sum(np.all(pred_int == y, axis=1))),
                "exact_total": int(count),
                "clipped": bool(np.any(y > limit) or np.any(pred_int > limit)),
                "overall": {
                    "labels": labels,
                    "matrix": overall.tolist(),
                    "correct": int(np.trace(overall)),
                    "total": int(overall.sum()),
                },
            },
        }

    def export_model_bytes(self) -> tuple[bytes, str]:
        with self._lock:
            if self.model is None:
                raise ValueError("Es gibt noch kein Modell zum Speichern.")
            arrays = [
                np.asarray(array, dtype=np.float32) for array in self.model.export_arrays()
            ]
            history = [list(entry) for entry in self.history][-4000:]
            meta = {
                "format": "topolab-model",
                "version": 2,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "arch": self.arch,
                "activation": self.config.net.activation,
                "config": self.config.model_dump(),
                "step": int(self.step),
                "train_loss": self.train_loss,
                "val_loss": self.val_loss,
                "best_val": self.best_val,
                "mae": [float(v) for v in self.mae],
                "exact": float(self.exact),
                "history": history,
                "dataset_composition": [
                    sample["composition"] for sample in self._dataset_samples
                ],
            }
            dataset_x = None if self._dataset_x is None else self._dataset_x.copy()
            dataset_y = None if self._dataset_y is None else self._dataset_y.copy()
            dataset_labels = (
                np.stack([sample["labels"] for sample in self._dataset_samples])
                if self._dataset_samples and self._dataset_x is not None
                else None
            )
        buffer = io.BytesIO()
        payload = {f"param_{idx}": array for idx, array in enumerate(arrays)}
        payload["meta"] = np.array(json.dumps(meta, ensure_ascii=False))
        if dataset_x is not None and dataset_y is not None:
            payload["dataset_x"] = dataset_x
            payload["dataset_y"] = dataset_y
        if dataset_labels is not None:
            payload["dataset_labels"] = dataset_labels
        np.savez_compressed(buffer, **payload)
        filename = f"topolab-{time.strftime('%Y%m%d-%H%M%S')}.topo.npz"
        return buffer.getvalue(), filename

    def import_model_bytes(self, data: bytes) -> dict[str, Any]:
        try:
            with np.load(io.BytesIO(data), allow_pickle=False) as archive:
                if "meta" not in archive:
                    raise ValueError("Meta-Daten fehlen")
                meta = json.loads(str(archive["meta"].item()))
                if meta.get("format") != "topolab-model":
                    raise ValueError("Unbekanntes Modellformat")
                array_names = sorted(
                    (name for name in archive.files if name.startswith("param_")),
                    key=lambda name: int(name.split("_", 1)[1]),
                )
                arrays = [archive[name].copy() for name in array_names]
                dataset_x = archive["dataset_x"].copy() if "dataset_x" in archive.files else None
                dataset_y = archive["dataset_y"].copy() if "dataset_y" in archive.files else None
                dataset_labels = (
                    archive["dataset_labels"].copy()
                    if "dataset_labels" in archive.files
                    else None
                )
        except Exception as exc:
            raise ValueError(f"Modell konnte nicht gelesen werden: {exc}") from exc

        try:
            arch = dict(meta["arch"])
            activation = str(meta.get("activation") or arch.get("activation") or "relu")
            widths = [int(w) for w in arch["widths"]]
            mode = str(arch.get("mode") or "flatten")
            if mode not in ("deepsets", "flatten"):
                raise ValueError(f"Unbekannter Encoder: {mode}")
            encoder_width = int(arch.get("encoder_width", 0))
            n_points = int(arch.get("n_points") or 0)
            saved_config = meta.get("config")
            if saved_config:
                cfg = AppConfig.model_validate(saved_config)
            else:
                cfg = self.config.model_copy(deep=True)
            if not n_points:
                n_points = int(cfg.data.n_points)
            saved_arch = dict(meta.get("arch") or {})
            arch = {
                "mode": mode,
                "widths": widths,
                "encoder_width": encoder_width,
                "n_points": n_points,
                "activation": activation,
                "encoder_activation": saved_arch.get("encoder_activation", activation),
                "activations": saved_arch.get("activations", []),
            }
            cfg.data.n_points = n_points
            cfg.net.encoder = mode
            cfg.net.encoder_width = max(8, encoder_width or 64)
            cfg.net.activation = activation
            cfg.net.layer_activations = [str(a) for a in arch.get("activations", [])][:-1]
            cfg.net.arch_mode = "manual"
            cfg.net.manual_widths = [int(w) for w in widths[1:-1]]
            cfg = AppConfig.model_validate(cfg.model_dump())
            model = make_model(arch, activation, 0)
            model.import_arrays(arrays)
            model.set_optimizer(cfg.train.optimizer)
            model.set_train_params(cfg.train.lr, cfg.train.weight_decay)
        except Exception as exc:
            raise ValueError(f"Modell passt nicht zur Architektur: {exc}") from exc

        def finite(value: Any) -> float | None:
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            return number if np.isfinite(number) else None

        history: deque[tuple[int, float, float | None, float, float]] = deque(maxlen=12000)
        for entry in meta.get("history") or []:
            if not isinstance(entry, (list, tuple)) or len(entry) < 5:
                continue
            train = finite(entry[1])
            mae = finite(entry[3])
            exact = finite(entry[4])
            if train is None or mae is None or exact is None:
                continue
            history.append((int(entry[0]), train, finite(entry[2]), mae, exact))

        with self._lock:
            self.config = cfg
            self.model = model
            self._clear_analysis_cache()
            self.arch = {
                **arch,
                "activation": activation,
                "params": int(model.num_params),
                "backend": "PyTorch" if TORCH_AVAILABLE else "NumPy",
            }
            self.running = False
            self.needs_restart = False
            self.error = None
            self.step = int(meta.get("step") or (history[-1][0] if history else 0))
            self.train_loss = finite(meta.get("train_loss"))
            self.val_loss = finite(meta.get("val_loss"))
            self.best_val = finite(meta.get("best_val"))
            mae = np.asarray(meta.get("mae") or [0.0, 0.0, 0.0], dtype=np.float64)
            self.mae = mae if mae.size == 3 else np.zeros(3, dtype=np.float64)
            self.exact = finite(meta.get("exact")) or 0.0
            self.sps = 0.0
            self.history = history
            self._last_sent_step = max(
                self.step, history[-1][0] if history else -1
            )
            self._reset_flag = False
            self._config_rev += 1
            self._data_rev += 1
            self._val_x = None
            self._val_y = None
            self._val_dirty = True
            self._step_times.clear()
            self._rng = np.random.default_rng(cfg.data.seed)
            self._clear_dataset_locked()
            restored = False
            if dataset_x is not None and dataset_y is not None:
                try:
                    n_points = int(n_points)
                    samples = []
                    compositions = meta.get("dataset_composition") or []
                    for idx in range(len(dataset_x)):
                        labels = (
                            dataset_labels[idx]
                            if dataset_labels is not None and idx < len(dataset_labels)
                            else np.zeros(n_points, dtype=np.int16)
                        )
                        composition = compositions[idx] if idx < len(compositions) else []
                        samples.append(
                            {
                                "points": np.asarray(dataset_x[idx], dtype=np.float32).reshape(n_points, 3),
                                "labels": np.asarray(labels, dtype=np.int16),
                                "betti": np.asarray(dataset_y[idx], dtype=np.float32),
                                "composition": composition,
                                "instances": len(composition),
                                "normalization_radius": 1.0,
                            }
                        )
                    self._dataset_samples = samples
                    self._dataset_x = np.asarray(dataset_x, dtype=np.float32)
                    self._dataset_y = np.asarray(dataset_y, dtype=np.float32)
                    self._dataset_rev = self._data_rev
                    self._dataset_active = []
                    self._perm = None
                    self._cursor = 0
                    self._epoch = 0
                    self._refresh_dataset_predictions_locked()
                    restored = True
                except Exception:
                    restored = False
            if not restored:
                self._seed_buffer_locked(cfg, min(32, int(cfg.data.dataset_size)))
            if self._dataset_samples:
                self._sample = self._dataset_samples[0]
                if (
                    self._dataset_pred is not None
                    and len(self._dataset_pred) > 0
                ):
                    self._sample_pred = self._dataset_pred[0].copy()
                else:
                    self._sample_pred = None
            else:
                self._sample = generate_sample(
                    cfg.data, np.random.default_rng(cfg.data.seed + 404), augment=True
                )
                self._sample_pred = None
            self._sample_id += 1
        self._emit(self._payload("none"))
        return self.state()

    def _payload(self, history_mode: str = "delta") -> dict[str, Any]:
        with self._lock:
            if self._starting:
                status = "starting"
            elif self.running:
                status = "running"
            elif self.model is not None and self.step > 0:
                status = "paused"
            else:
                status = "idle"
            if history_mode == "full":
                entries = [list(h) for h in self.history]
            elif history_mode == "delta":
                entries = [list(h) for h in self.history if h[0] > self._last_sent_step]
                if self.history:
                    self._last_sent_step = self.history[-1][0]
            else:
                entries = []
            reset = self._reset_flag
            self._reset_flag = False
            startup_finished = self._startup_finished
            self._startup_finished = False
            payload = {
                "type": "snapshot",
                "status": status,
                "starting": bool(self._starting),
                "startup_finished": bool(startup_finished),
                "stage_key": self._stage_key,
                "stage": self._stage,
                "running": bool(self.running),
                "needs_restart": bool(self.needs_restart),
                "step": int(self.step),
                "backend": BACKEND_NAME,
                "train_loss": None if self.train_loss is None else round(float(self.train_loss), 6),
                "val_loss": None if self.val_loss is None else round(float(self.val_loss), 6),
                "best_val": None if self.best_val is None else round(float(self.best_val), 6),
                "mae": [round(float(v), 4) for v in self.mae],
                "exact": round(float(self.exact), 4),
                "sps": round(float(self.sps), 2) if self.running and not self._starting else 0.0,
                "lr": float(self.config.train.lr),
                "arch": self.arch,
                "sample": self._public_sample(self._sample, self._sample_pred, self._sample_id),
                "dataset": self._public_dataset(),
                "dataset_total": len(self._dataset_samples),
                "dataset_truncated": len(self._dataset_samples) > 64,
                "dataset_active": [int(v) for v in self._dataset_active],
                "dataset_size": int(self.config.data.dataset_size),
                "new_ratio": float(self.config.data.new_ratio),
                "refresh_rate": float(self.config.data.refresh_rate),
                "epoch": int(self._epoch),
                "confusion": self._confusion,
                "history": entries,
                "reset": bool(reset),
                "error": self.error,
                "config_revision": int(self._config_rev),
            }
        return payload

    def state(self) -> dict[str, Any]:
        with self._lock:
            history = [list(h) for h in self.history]
            if history:
                self._last_sent_step = history[-1][0]
        return {
            "config": self.config.model_dump(),
            "snapshot": self._payload("none"),
            "history": history,
            "backend": BACKEND_NAME,
            "torch_available": TORCH_AVAILABLE,
        }

    def config_state(self) -> dict[str, Any]:
        return {
            "config": self.config.model_dump(),
            "snapshot": self._payload("none"),
            "backend": BACKEND_NAME,
        }
