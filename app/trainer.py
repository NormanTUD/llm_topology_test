from __future__ import annotations

import io
import json
import threading
import time
from collections import deque
from typing import Any, Callable

import numpy as np

from .config import AppConfig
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
        self._batch: list[tuple[dict[str, Any], np.ndarray | None]] = [(self._sample, None)]

    # ------------------------------------------------------------------ setup
    def set_emit(self, callback: Callable[[dict[str, Any]], None]) -> None:
        self._emit_cb = callback

    def shutdown(self) -> None:
        self._stop.set()
        self._wake.set()

    def _ensure_thread(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, name="topo-trainer", daemon=True)
            self._thread.start()

    # ----------------------------------------------------------------- events
    def start(self) -> dict[str, Any]:
        with self._lock:
            if self.running:
                return self._payload("delta")
            rebuilt = False
            if self.model is None or self.needs_restart:
                try:
                    self._build_model_locked()
                    rebuilt = True
                except Exception as exc:  # pragma: no cover - defensive
                    self.error = f"Modell konnte nicht gebaut werden: {exc}"
                    self.running = False
                    self._wake.set()
                    return self._payload("delta")
            if rebuilt:
                self._sample = generate_sample(
                    self.config.data, self._rng, augment=True
                )
                self._sample_pred = None
                self._sample_id += 1
                self._batch = [(self._sample, None)]
            self.running = True
            self.error = None
            self._last_emit = 0.0
        self._ensure_thread()
        self._wake.set()
        payload = self._payload("delta")
        self._emit(payload)
        return payload

    def pause(self) -> dict[str, Any]:
        with self._lock:
            self.running = False
            self.sps = 0.0
        self._wake.set()
        payload = self._payload("delta")
        self._emit(payload)
        return payload

    def reset(self) -> dict[str, Any]:
        with self._lock:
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
            self._reset_flag = True
            self._val_x = None
            self._val_y = None
            self._val_dirty = True
            self._rng = np.random.default_rng(self.config.data.seed)
            try:
                self._build_model_locked()
            except Exception as exc:  # pragma: no cover - defensive
                self.error = f"Modell konnte nicht gebaut werden: {exc}"
                self.model = None
            self._sample = generate_sample(
                self.config.data, np.random.default_rng(self.config.data.seed + 101), augment=True
            )
            self._sample_pred = None
            self._sample_id += 1
            self._batch = [(self._sample, None)]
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
            self._batch = [(sample, pred)]
        payload = self._payload("delta")
        self._emit(payload)
        return payload

    def apply_config(self, cfg: AppConfig) -> dict[str, Any]:
        with self._lock:
            old = self.config
            arch_changed = old.data.n_points != cfg.data.n_points or old.net != cfg.net
            data_changed = old.data != cfg.data
            val_config_changed = (
                old.train.val_size != cfg.train.val_size
                or old.train.val_augment != cfg.train.val_augment
            )
            self.config = cfg
            self._config_rev += 1
            if data_changed or val_config_changed:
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
        self.arch = {
            "mode": arch_spec["mode"],
            "widths": [int(w) for w in arch_spec["widths"]],
            "encoder_width": int(arch_spec["encoder_width"]),
            "n_points": int(arch_spec["n_points"]),
            "activation": cfg.net.activation,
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
        self._batch = []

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
            self._batch = [(sample, pred)]

    def _generate_batch(
        self, cfg: AppConfig, batch_size: int
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        x = np.empty((batch_size, cfg.input_dim), dtype=np.float32)
        y = np.empty((batch_size, cfg.output_dim), dtype=np.float32)
        samples: list[dict[str, Any]] = []
        for idx in range(batch_size):
            sample = generate_sample(cfg.data, self._rng, augment=True)
            x[idx] = sample["points"].reshape(-1)
            y[idx] = sample["betti"]
            samples.append(sample)
        return x, y, samples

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
                elapsed = time.perf_counter() - began
                with self._lock:
                    limit = self.config.train.steps_per_sec
                if limit > 0:
                    target = 1.0 / limit
                    if elapsed < target:
                        time.sleep(target - elapsed)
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
            batch_size = cfg.train.batch_size
        val_x, val_y = self._ensure_val(cfg)
        x, y, samples = self._generate_batch(cfg, batch_size)

        with self._lock:
            if (
                not self.running
                or self.model is None
                or self.needs_restart
                or self.config.data.n_points != n_points
            ):
                return
            loss = self.model.train_batch(x, y, cfg.train.loss, cfg.train.grad_clip)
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
            self._batch = [
                (sample, pred[idx].copy()) for idx, sample in enumerate(samples)
            ]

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
        if pred is not None and not self.needs_restart and np.all(np.isfinite(pred)):
            pred_list = [round(float(v), 4) for v in pred]
            rounded_list = [int(max(0.0, np.floor(float(v) + 0.5))) for v in pred]
        return {
            "id": sample_id,
            "points": [round(float(v), 4) for v in points.reshape(-1)],
            "labels": labels.astype(int).tolist(),
            "source_points": source_points,
            "composition": sample["composition"],
            "betti": [int(v) for v in sample["betti"]],
            "pred": pred_list,
            "pred_rounded": rounded_list,
            "instances": int(sample["instances"]),
        }

    def _public_batch(self) -> list[dict[str, Any]]:
        if not self._batch:
            return []
        items = self._batch[:64]
        per_points = max(40, min(128, 16000 // max(1, len(items))))
        out: list[dict[str, Any]] = []
        for idx, (sample, pred) in enumerate(items):
            public = self._public_sample(
                sample, pred, f"{self.step}:{idx}", max_points=per_points
            )
            if public is not None:
                public["slot"] = idx
                out.append(public)
        return out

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
                "version": 1,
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
            }
        buffer = io.BytesIO()
        payload = {f"param_{idx}": array for idx, array in enumerate(arrays)}
        payload["meta"] = np.array(json.dumps(meta, ensure_ascii=False))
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
            arch = {
                "mode": mode,
                "widths": widths,
                "encoder_width": encoder_width,
                "n_points": n_points,
            }
            cfg.data.n_points = n_points
            cfg.net.encoder = mode
            cfg.net.encoder_width = max(8, encoder_width or 64)
            cfg.net.activation = activation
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
            self._sample = generate_sample(
                cfg.data, np.random.default_rng(cfg.data.seed + 404), augment=True
            )
            try:
                self._sample_pred = model.predict(self._sample["points"].reshape(1, -1))[0]
            except Exception:
                self._sample_pred = None
            self._sample_id += 1
            self._batch = [(self._sample, self._sample_pred)]
        self._emit(self._payload("none"))
        return self.state()

    def _payload(self, history_mode: str = "delta") -> dict[str, Any]:
        with self._lock:
            if self.running:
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
            payload = {
                "type": "snapshot",
                "status": status,
                "running": bool(self.running),
                "needs_restart": bool(self.needs_restart),
                "step": int(self.step),
                "backend": BACKEND_NAME,
                "train_loss": None if self.train_loss is None else round(float(self.train_loss), 6),
                "val_loss": None if self.val_loss is None else round(float(self.val_loss), 6),
                "best_val": None if self.best_val is None else round(float(self.best_val), 6),
                "mae": [round(float(v), 4) for v in self.mae],
                "exact": round(float(self.exact), 4),
                "sps": round(float(self.sps), 2) if self.running else 0.0,
                "lr": float(self.config.train.lr),
                "arch": self.arch,
                "sample": self._public_sample(self._sample, self._sample_pred, self._sample_id),
                "batch": self._public_batch(),
                "batch_total": len(self._batch),
                "batch_truncated": len(self._batch) > 64,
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
