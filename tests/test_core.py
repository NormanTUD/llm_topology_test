from __future__ import annotations

import math
import time
import unittest

import numpy as np

from app.config import AppConfig, DataConfig, NetConfig, ShapeRow, TrainConfig
from app.nn import NumpyDeepSets, NumpyFlat, make_model, sample_architecture
from app.shapes import (
    ShapeInstance,
    betti_for,
    generate_sample,
    place_instances,
    shape_metadata,
)
from app.trainer import TrainingSession


def sample(rows, n=128, seed=0, **kwargs):
    cfg = DataConfig(composition=rows, n_points=n, **kwargs)
    return generate_sample(cfg, np.random.default_rng(seed), augment=True)


class TopologyTests(unittest.TestCase):
    def test_two_tori_are_additive(self):
        result = sample(
            [ShapeRow(type="torus", count_min=2, count_max=2, mode="surface")],
            n=128,
        )
        self.assertEqual(result["betti"].tolist(), [2.0, 4.0, 2.0])
        self.assertEqual(result["instances"], 2)
        self.assertEqual(result["points"].shape, (128, 3))
        self.assertTrue(np.isfinite(result["points"]).all())

    def test_three_circles_plus_torus(self):
        result = sample(
            [
                ShapeRow(type="circle", count_min=3, count_max=3, mode="surface"),
                ShapeRow(type="torus", count_min=1, count_max=1, mode="surface"),
            ],
            n=160,
        )
        self.assertEqual(result["betti"].tolist(), [4.0, 5.0, 1.0])
        self.assertEqual(result["instances"], 4)

    def test_every_shape_and_mode(self):
        for kind in shape_metadata()["order"]:
            for mode in ("surface", "volume"):
                for n_param in ((1, 2) if kind == "ntorus" else (2,)):
                    result = sample(
                        [ShapeRow(type=kind, count_min=1, count_max=1, mode=mode, n=n_param)],
                        n=96,
                    )
                    expected = betti_for(kind, mode, n_param)
                    self.assertEqual(
                        result["betti"].tolist(),
                        [float(v) for v in expected],
                        f"{kind}/{mode}/n={n_param}",
                    )
                    self.assertTrue(np.isfinite(result["points"]).all())

    def test_auto_mix_uses_row_pool(self):
        cfg = DataConfig(
            composition=[ShapeRow(type="circle", count_min=1, count_max=2)],
            auto_mix=True,
            n_points=128,
        )
        rng = np.random.default_rng(4)
        for _ in range(12):
            result = generate_sample(cfg, rng, augment=True)
            kinds = {entry["kind"] for entry in result["composition"]}
            self.assertEqual(kinds, {"circle"})

    def test_new_topology_families(self):
        cases = {
            "hopf": (2, (2, 4, 2)),
            "chain": (4, (4, 8, 4)),
            "borromean": (3, (3, 6, 3)),
            "pants": (4, (1, 3, 0)),
            "genus": (3, (1, 6, 1)),
            "torusknot": (5, (1, 1, 0)),
        }
        for kind, (n, betti) in cases.items():
            result = sample(
                [ShapeRow(type=kind, count_min=1, count_max=1, mode="surface", n=n, n_min=n, n_max=n)],
                n=192,
            )
            self.assertEqual(result["betti"].tolist(), [float(v) for v in betti], kind)
            self.assertEqual(result["instances"], 1)
            self.assertTrue(np.isfinite(result["points"]).all())
            self.assertGreaterEqual(len(np.unique(result["labels"])), 1)

    def test_ntorus_n_range(self):
        cfg = DataConfig(
            composition=[
                ShapeRow(
                    type="ntorus", count_min=8, count_max=8,
                    size_min=0.6, size_max=1.0, mode="surface", n_min=1, n_max=2,
                )
            ],
            n_points=128,
            dataset_size=20,
        )
        seen = set()
        for seed in range(8):
            result = generate_sample(cfg, np.random.default_rng(seed), augment=True)
            ns = [item["n"] for item in result["composition"]]
            seen.update(ns)
            self.assertEqual(result["betti"][0], 8.0)
            self.assertEqual(result["betti"][1], float(sum(ns)))
            self.assertEqual(result["betti"][2], float(sum(n * (n - 1) // 2 for n in ns)))
        self.assertEqual(seen, {1, 2})

    def test_normalization_and_deformation(self):
        cfg = DataConfig(
            composition=[ShapeRow(type="torus", count_min=2, count_max=2)],
            n_points=128,
            deform=0.65,
            noise=0.0,
        )
        result = generate_sample(cfg, np.random.default_rng(5), augment=True)
        radii = np.linalg.norm(result["points"], axis=1)
        self.assertLessEqual(float(radii.max()), 1.0001)
        self.assertEqual(result["betti"].tolist(), [2.0, 4.0, 2.0])
        self.assertTrue(np.isfinite(result["points"]).all())

    def test_stretch_is_a_homeomorphism(self):
        rows = [ShapeRow(type="torus", count_min=2, count_max=2)]
        clean = sample(rows, n=128, seed=8)
        stretched = sample(rows, n=128, seed=8, stretch=1.0, deform=0.35)
        self.assertEqual(clean["betti"].tolist(), stretched["betti"].tolist())
        self.assertTrue(np.isfinite(stretched["points"]).all())
        self.assertGreater(
            float(np.max(np.abs(clean["points"] - stretched["points"]))), 0.01
        )

    def test_disjoint_placement(self):
        instances = [
            ShapeInstance(kind="sphere", mode="surface", size=0.4, betti=(1, 0, 1))
            for _ in range(7)
        ]
        radii = [0.4] * len(instances)
        place_instances(instances, radii, np.random.default_rng(7))
        centers = np.array([inst.center for inst in instances])
        for i in range(len(instances)):
            for j in range(i + 1, len(instances)):
                dist = float(np.linalg.norm(centers[i] - centers[j]))
                self.assertGreater(dist, radii[i] + radii[j] - 1e-9)


class ModelTests(unittest.TestCase):
    def test_architecture_modes(self):
        cfg = NetConfig(
            encoder="deepsets",
            encoder_width=8,
            arch_mode="manual",
            manual_widths=[32, 16],
            layer_activations=["tanh", "sin"],
        )
        arch = sample_architecture(cfg, 12 * 3, 3, np.random.default_rng(0))
        self.assertEqual(arch["mode"], "deepsets")
        self.assertEqual(arch["widths"], [16, 32, 16, 3])
        self.assertEqual(arch["n_points"], 12)
        self.assertEqual(arch["activations"][:2], ["tanh", "sin"])

        cfg.encoder = "flatten"
        arch = sample_architecture(cfg, 12 * 3, 3, np.random.default_rng(0))
        self.assertEqual(arch["mode"], "flatten")
        self.assertEqual(arch["widths"], [36, 32, 16, 3])
        self.assertEqual(arch["activations"][:2], ["tanh", "sin"])

    def test_flat_and_deepsets_loss_decrease(self):
        rng = np.random.default_rng(3)
        n, count = 16, 48
        x = rng.normal(size=(count, n, 3)).astype(np.float32)
        y = np.stack(
            [
                x.mean(axis=(1, 2)),
                x.std(axis=(1, 2)),
                x.max(axis=(1, 2)),
            ],
            axis=1,
        ).astype(np.float32)

        for mode in ("deepsets", "flatten"):
            arch = {
                "mode": mode,
                "widths": [16, 24, 3] if mode == "deepsets" else [n * 3, 24, 3],
                "encoder_width": 8,
                "n_points": n,
            }
            model = make_model(arch, "tanh", 1)
            model.set_optimizer("adam")
            model.set_train_params(3e-3, 0.0)
            inp = x.reshape(count, -1) if mode == "flatten" else x
            first = model.eval_loss(inp, y, "mse")
            for _ in range(160):
                last = model.train_batch(inp, y, "mse", 1.0)
            self.assertLess(last, first * 0.6, f"{mode} loss did not decrease")

    def test_model_export_import_roundtrip(self):
        cfg = AppConfig(
            data=DataConfig(
                composition=[ShapeRow(type="torus", count_min=2, count_max=2)],
                n_points=64,
                seed=12,
            ),
            net=NetConfig(
                encoder="deepsets",
                encoder_width=16,
                arch_mode="manual",
                manual_widths=[32, 16],
                activation="tanh",
            ),
            train=TrainConfig(batch_size=8, val_size=16, val_every=4, steps_per_sec=30),
        )
        source = TrainingSession()
        source.set_emit(lambda payload: None)
        source.apply_config(cfg)
        source.start()
        deadline = time.time() + 20
        while source.step < 8 and time.time() < deadline:
            time.sleep(0.05)
        source.pause()
        fixed = generate_sample(cfg.data, np.random.default_rng(999), augment=True)
        with source._lock:
            before = source.model.predict(fixed["points"].reshape(1, -1))[0]
        data, filename = source.export_model_bytes()
        self.assertTrue(filename.endswith(".topo.npz"))
        self.assertGreater(len(data), 1000)

        target = TrainingSession()
        target.set_emit(lambda payload: None)
        state = target.import_model_bytes(data)
        with target._lock:
            after = target.model.predict(fixed["points"].reshape(1, -1))[0]
        self.assertEqual(state["snapshot"]["arch"]["mode"], "deepsets")
        self.assertEqual(state["snapshot"]["arch"]["widths"], [32, 32, 16, 3])
        self.assertGreaterEqual(state["snapshot"]["step"], 8)
        self.assertTrue(len(state["history"]) > 0)
        self.assertLess(float(np.max(np.abs(before - after))), 1e-6)
        source.shutdown()
        target.shutdown()

    def test_analysis_and_unseen_test(self):
        cfg = AppConfig(
            data=DataConfig(
                composition=[ShapeRow(type="torus", count_min=1, count_max=1)],
                n_points=32,
                dataset_size=8,
                seed=4,
            ),
            net=NetConfig(
                encoder="deepsets",
                encoder_width=8,
                arch_mode="manual",
                manual_widths=[16],
                activation="tanh",
            ),
            train=TrainConfig(batch_size=4, val_size=16, val_every=2, steps_per_sec=30),
        )
        session = TrainingSession()
        session.set_emit(lambda payload: None)
        session.apply_config(cfg)
        session.start()
        deadline = time.time() + 20
        while session.step < 2 and time.time() < deadline:
            time.sleep(0.05)
        session.pause()
        analysis = session.analyze(
            sample_index=1, layer_id=None, source="examples", maxdim=1, output_index=1
        )
        self.assertTrue(analysis["pca"]["coords"])
        self.assertEqual(len(analysis["saliency"]["importance"]), 32)
        self.assertIn("forward", analysis["formulas"])
        self.assertTrue(analysis["layer_catalog"])
        self.assertIn("available", analysis["tda"])
        mechanism = session.analyze_mechanism()
        self.assertTrue(mechanism["rows"])
        self.assertTrue(mechanism["cka"])
        self.assertTrue(mechanism["best_by_dim"])
        self.assertIn("Output", mechanism["insight"])
        self.assertGreaterEqual(mechanism["n_layers"], 5)
        self.assertIn(mechanism["phase"], {"early", "fitting", "solved"})
        self.assertIn("stage", mechanism["rows"][0])
        self.assertTrue(any(row["stage"] == "encoder" for row in mechanism["rows"]))
        self.assertIn("compute_ms", mechanism)
        self.assertIn("coords3", mechanism["journey"][0])
        self.assertEqual(len(mechanism["journey"][0]["coords3"][0]), 3)
        self.assertTrue(mechanism["circuits"]["available"])
        self.assertIn("dimensions", mechanism["circuits"])
        self.assertIn("separable_from", mechanism)
        summary = session.model_summary()
        self.assertTrue(summary["rows"])
        self.assertGreater(summary["total_params"], 0)
        self.assertIn("param_share", summary["rows"][0])
        cached = session.analyze_mechanism()
        self.assertTrue(cached["cached"])
        cached_analysis = session.analyze(
            sample_index=1, layer_id=None, source="examples", maxdim=1, output_index=1
        )
        self.assertTrue(cached_analysis["cached"])
        payload = session._payload("delta")
        self.assertIsNotNone(payload["confusion"])
        self.assertEqual(len(payload["confusion"]["matrices"]), 3)
        self.assertIn("overall", payload["confusion"])

        test_data = DataConfig(
            composition=[
                ShapeRow(type="circle", count_min=2, count_max=2),
                ShapeRow(type="trefoil", count_min=1, count_max=1),
            ],
            n_points=64,
            dataset_size=4,
            seed=99,
        )
        result = session.generate_test(test_data, count=4, seed=123)
        self.assertEqual(result["count"], 4)
        self.assertEqual(result["n_points"], 32)
        self.assertEqual(len(result["examples"]), 4)
        self.assertEqual(len(result["confusion"]["matrices"]), 3)
        self.assertIn("exact", result["metrics"])
        session.shutdown()

    def test_deepsets_gradient(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(4, 6, 3)).astype(np.float32)
        y = rng.normal(size=(4, 3)).astype(np.float32)
        model = NumpyDeepSets([16, 12, 3], "tanh", 1, 8, 6)
        model.set_optimizer("sgd")
        model.set_train_params(1.0, 0.0)
        old = [p.copy() for p in model.params]
        model.train_batch(x, y, "mse", 0.0)
        grads = [before - after for before, after in zip(old, model.params)]
        model.params = [before.copy() for before in old]
        model.w1, model.b1, model.w2, model.b2 = model.params[:4]
        model.head = [
            (model.params[4 + 2 * i], model.params[5 + 2 * i])
            for i in range(len(model.head))
        ]
        for param_idx, param in enumerate(model.params):
            for flat_idx in (0, param.size // 2, param.size - 1):
                index = tuple(np.unravel_index(flat_idx, param.shape))
                original = param[index]
                eps = 1e-3
                param[index] = original + eps
                plus = model.eval_loss(x, y, "mse")
                param[index] = original - eps
                minus = model.eval_loss(x, y, "mse")
                param[index] = original
                numeric = (plus - minus) / (2 * eps)
                self.assertAlmostEqual(
                    float(numeric),
                    float(grads[param_idx][index]),
                    places=3,
                    msg=f"gradient mismatch in param {param_idx}",
                )


class TrainerSmokeTest(unittest.TestCase):
    def test_generate_samples_for_torus_mix(self):
        session = TrainingSession()
        betti_values = set()
        for count in range(1, 6):
            cfg = DataConfig(
                composition=[ShapeRow(type="torus", count_min=count, count_max=count)],
                n_points=128,
                seed=count,
            )
            result = session.generate_samples(cfg, count=1, seed=100 + count, augment=True)
            self.assertEqual(result["count"], 1)
            sample = result["samples"][0]
            self.assertEqual(sample["instances"], count)
            self.assertEqual(sample["betti"], [count, 2 * count, count])
            self.assertGreaterEqual(len(sample["points"]) // 3, 32)
            betti_values.add(tuple(sample["betti"]))
        self.assertEqual(len(betti_values), 5)
        session.shutdown()

    def test_session_runs_and_emits(self):
        cfg = DataConfig(
            composition=[ShapeRow(type="torus", count_min=1, count_max=1)],
            n_points=32,
            seed=1,
        )
        net = NetConfig(
            encoder="deepsets",
            encoder_width=8,
            arch_mode="manual",
            manual_widths=[16],
            activation="relu",
        )
        session = TrainingSession()
        messages = []
        session.set_emit(messages.append)
        session.apply_config(
            AppConfig(
                data=cfg,
                net=net,
                train=TrainConfig(batch_size=4, val_size=16, val_every=4, steps_per_sec=30),
            )
        )
        session.start()
        deadline = time.time() + 3.0
        while session.step < 2 and time.time() < deadline:
            time.sleep(0.05)
        session.pause()
        self.assertGreaterEqual(session.step, 2)
        self.assertTrue(messages)
        payload = session._payload("delta")
        self.assertIn("sample", payload)
        self.assertEqual(payload["arch"]["mode"], "deepsets")
        self.assertGreaterEqual(payload["dataset_total"], 1)
        self.assertEqual(len(payload["dataset"]), payload["dataset_total"])
        self.assertGreaterEqual(len(payload["dataset_active"]), 1)
        self.assertLessEqual(len(payload["dataset_active"]), 4)
        self.assertLessEqual(payload["dataset_total"], cfg.dataset_size)
        self.assertGreaterEqual(payload["dataset_total"], 1)
        self.assertIn("points", payload["dataset"][0])
        self.assertIn("betti", payload["dataset"][0])
        session.shutdown()


if __name__ == "__main__":
    unittest.main()
