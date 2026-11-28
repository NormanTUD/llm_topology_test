"""Parametric point-cloud generation with analytic Betti numbers.

Every generated cloud is a disjoint union of parametric shape instances.
Because the components are placed with non-overlapping bounding spheres, the
Betti numbers of the union are exactly the sum of the components' Betti
numbers.  Optional smooth warps are global diffeomorphisms (Lipschitz
constant < 1), so they preserve the topology while making the clouds look
organic.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from math import ceil, pi, sqrt
from typing import Any

import numpy as np

from .config import DataConfig, ShapeRow

TAU = 2.0 * pi
_SAMPLE_UID = itertools.count(1)


@dataclass(frozen=True)
class ShapeSpec:
    label: str
    short: str
    betti_surface: tuple[int, int, int]
    betti_volume: tuple[int, int, int]
    supports_volume: bool
    formula: str
    n_min: int = 2
    n_max: int = 2
    n_default: int = 2
    n_label: str = "n"


SHAPE_SPECS: dict[str, ShapeSpec] = {
    "circle": ShapeSpec(
        "Kreis S¹", "S¹", (1, 1, 0), (1, 1, 0), True,
        "S¹: b = (1, 1, 0); verdickt bleibt b₁ = 1",
    ),
    "sphere": ShapeSpec(
        "Kugel S²", "S²", (1, 0, 1), (1, 0, 0), True,
        "S²-Oberfläche: (1, 0, 1) · Vollkugel: (1, 0, 0)",
    ),
    "torus": ShapeSpec(
        "Torus T²", "T²", (1, 2, 1), (1, 1, 0), True,
        "T²-Oberfläche: (1, 2, 1) · Volltorus: (1, 1, 0)",
    ),
    "ntorus": ShapeSpec(
        "n-Torus Tⁿ", "Tⁿ", (1, 2, 1), (1, 1, 0), True,
        "Tⁿ-Oberfläche: b₁ = n, b₂ = C(n,2) · 3D erlaubt n ≤ 2",
        1, 2, 2, "n",
    ),
    "cylinder": ShapeSpec(
        "Zylinder S¹×I", "S¹×I", (1, 1, 0), (1, 0, 0), True,
        "Mantel: (1, 1, 0) · Vollzylinder: (1, 0, 0)",
    ),
    "trefoil": ShapeSpec(
        "Kleeblattknoten", "Knoten", (1, 1, 0), (1, 1, 0), True,
        "Knoten ≅ S¹: b = (1, 1, 0)",
    ),
    "mobius": ShapeSpec(
        "Möbiusband", "Möbius", (1, 1, 0), (1, 1, 0), True,
        "Möbiusband: b = (1, 1, 0) (H₁ ganzzahlig)",
    ),
    "hopf": ShapeSpec(
        "Hopf-Link · 2 Tori", "Hopf", (2, 4, 2), (2, 4, 2), False,
        "Zwei homöomorphe Torusflächen, verschlungen: b = (2, 4, 2). "
        "Die Verschlingung ist eine Einbettungseigenschaft, keine Betti-Zahl.",
        2, 2, 2, "Glieder",
    ),
    "chain": ShapeSpec(
        "Torus-Kette · n Glieder", "Kette", (2, 4, 2), (2, 4, 2), False,
        "n verschlungene Torusflächen: b = (n, 2n, n). "
        "Homöomorph zur disjunkten Union von n Tori.",
        2, 5, 2, "Glieder",
    ),
    "borromean": ShapeSpec(
        "Borromäische Ringe", "Borrom.", (3, 6, 3), (3, 6, 3), False,
        "Drei paarweise nicht verschlungene, insgesamt aber verschlungene Torusflächen: b = (3, 6, 3).",
        3, 3, 3, "Glieder",
    ),
    "pants": ShapeSpec(
        "Hosenfläche · n Löcher", "Hose", (1, 2, 0), (1, 2, 0), False,
        "S² mit n Randkreisen: b = (1, n−1, 0). n=3 ist die klassische Hose; "
        "2g−2 Hosen zerlegen eine geschlossene Genus-g-Fläche.",
        2, 6, 3, "Löcher",
    ),
    "genus": ShapeSpec(
        "Genus-g-Fläche", "Genus", (1, 4, 1), (1, 4, 1), False,
        "Geschlossene orientierbare Fläche vom Geschlecht g: b = (1, 2g, 1). "
        "Hosenzerlegung: 2g−2 Hosen für g ≥ 2.",
        2, 4, 2, "g",
    ),
    "torusknot": ShapeSpec(
        "Torusknoten T(2,q)", "T(2,q)", (1, 1, 0), (1, 1, 0), True,
        "Torusknoten liegen als Knoten auf einem Torus; topologisch S¹, b = (1, 1, 0).",
        2, 7, 3, "q",
    ),
}


@dataclass
class ShapeInstance:
    kind: str
    mode: str
    size: float
    n_param: int = 2
    ratio: float = 0.32
    betti: tuple[int, int, int] = (1, 0, 0)
    center: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))

    def public(self, index: int) -> dict[str, Any]:
        spec = SHAPE_SPECS[self.kind]
        return {
            "index": index,
            "kind": self.kind,
            "label": spec.label,
            "short": spec.short,
            "mode": self.mode,
            "size": round(float(self.size), 4),
            "n": int(self.n_param),
            "betti": [int(v) for v in self.betti],
        }


def betti_for(kind: str, mode: str, n_param: int = 2) -> tuple[int, int, int]:
    spec = SHAPE_SPECS[kind]
    n = int(np.clip(n_param, spec.n_min, spec.n_max))
    if kind == "ntorus":
        n = int(np.clip(n, 1, 2))
        if mode == "surface":
            return (1, n, n * (n - 1) // 2)
        return (1, 1, 0)
    if kind == "chain":
        return (n, 2 * n, n)
    if kind == "pants":
        return (1, n - 1, 0)
    if kind == "genus":
        return (1, 2 * n, 1)
    if kind == "hopf":
        return (2, 4, 2)
    if kind == "borromean":
        return (3, 6, 3)
    if kind == "torusknot":
        return (1, 1, 0)
    return spec.betti_volume if mode == "volume" else spec.betti_surface


def shape_metadata() -> dict[str, Any]:
    return {
        "order": list(SHAPE_SPECS.keys()),
        "specs": {
            key: {
                "label": spec.label,
                "short": spec.short,
                "betti_surface": list(spec.betti_surface),
                "betti_volume": list(spec.betti_volume),
                "supports_volume": spec.supports_volume,
                "formula": spec.formula,
                "n_min": spec.n_min,
                "n_max": spec.n_max,
                "n_default": spec.n_default,
                "n_label": spec.n_label,
            }
            for key, spec in SHAPE_SPECS.items()
        },
        "betti_labels": ["b₀", "b₁", "b₂"],
        "betti_hint": "Disjunkte Union ⇒ Betti-Zahlen addieren sich exakt.",
    }


def _random_axis(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    norm = np.linalg.norm(v)
    if norm < 1e-12:
        return np.array([0.0, 0.0, 1.0])
    return v / norm


def _axis_angle_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    x, y, z = axis
    c = np.cos(angle)
    s = np.sin(angle)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float64,
    )


def _random_rotation(rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    if strength <= 0.0:
        return np.eye(3)
    axis = _random_axis(rng)
    angle = rng.uniform(0.0, TAU) * float(np.clip(strength, 0.0, 1.0))
    return _axis_angle_rotation(axis, angle)


def _sample_composition(cfg: DataConfig, rng: np.random.Generator) -> list[ShapeInstance]:
    instances: list[ShapeInstance] = []
    if cfg.auto_mix:
        cap = max(1, cfg.n_points // 8)
        pool = list(cfg.composition)
        if not pool:
            pool = [
                ShapeRow(type=kind, count_min=1, count_max=3, size_min=0.55, size_max=1.15, mode="surface")
                for kind in SHAPE_SPECS
            ]
        n_types = int(rng.integers(1, min(3, len(pool), cap) + 1))
        chosen = rng.choice(len(pool), size=n_types, replace=False)
        for pool_idx in chosen:
            if len(instances) >= cap:
                break
            row = pool[int(pool_idx)]
            lo = max(1, row.count_min)
            hi = max(lo, row.count_max)
            count = int(rng.integers(lo, hi + 1))
            for _ in range(count):
                if len(instances) >= cap:
                    break
                size = float(rng.uniform(row.size_min, row.size_max))
                n_choice = int(rng.integers(int(row.n_min or row.n), int(row.n_max or row.n) + 1))
                instances.append(_make_instance(row.type, row.mode, size, rng, n_param=n_choice))
    else:
        for row in cfg.composition:
            count = int(rng.integers(row.count_min, row.count_max + 1))
            for _ in range(count):
                size = float(rng.uniform(row.size_min, row.size_max))
                n_choice = int(rng.integers(int(row.n_min or row.n), int(row.n_max or row.n) + 1))
                instances.append(_make_instance(row.type, row.mode, size, rng, n_param=n_choice))
    if not instances:
        instances.append(_make_instance("torus", "surface", 1.0, rng))
    rng.shuffle(instances)
    return instances


def _make_instance(
    kind: str,
    mode: str,
    size: float,
    rng: np.random.Generator,
    n_param: int = 2,
) -> ShapeInstance:
    spec = SHAPE_SPECS[kind]
    if mode == "auto":
        mode = "surface" if rng.random() < 0.74 or not spec.supports_volume else "volume"
    if mode == "volume" and not spec.supports_volume:
        mode = "surface"
    n = int(np.clip(n_param, spec.n_min, spec.n_max))
    if kind == "circle":
        ratio = float(rng.uniform(0.12, 0.24))
    elif kind in ("torus", "ntorus", "genus"):
        ratio = float(rng.uniform(0.18, 0.30) if kind == "genus" else rng.uniform(0.24, 0.42))
    elif kind in ("hopf", "chain", "borromean"):
        ratio = float(rng.uniform(0.14, 0.19))
    elif kind == "torusknot":
        ratio = float(rng.uniform(0.08, 0.13))
    elif kind == "cylinder":
        ratio = float(rng.uniform(0.45, 0.65))
    else:
        ratio = 0.0
    return ShapeInstance(
        kind=kind,
        mode=mode,
        size=float(size),
        n_param=n,
        ratio=ratio,
        betti=betti_for(kind, mode, n),
    )


def _sample_circle(inst: ShapeInstance, count: int, rng: np.random.Generator) -> np.ndarray:
    theta = rng.uniform(0.0, TAU, count)
    if inst.mode == "volume":
        r = inst.size * inst.ratio * np.sqrt(rng.uniform(0.0, 1.0, count))
        phi = rng.uniform(0.0, TAU, count)
        ring = inst.size + r * np.cos(phi)
        return np.column_stack(
            [ring * np.cos(theta), ring * np.sin(theta), r * np.sin(phi)]
        )
    return np.column_stack(
        [inst.size * np.cos(theta), inst.size * np.sin(theta), np.zeros(count)]
    )


def _sample_sphere(inst: ShapeInstance, count: int, rng: np.random.Generator) -> np.ndarray:
    direction = rng.normal(size=(count, 3))
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
    if inst.mode == "volume":
        radius = inst.size * np.cbrt(rng.uniform(0.0, 1.0, count))
    else:
        radius = np.full(count, inst.size)
    return direction * radius[:, None]


def _sample_torus_surface(
    count: int, major: float, minor: float, rng: np.random.Generator
) -> np.ndarray:
    theta = rng.uniform(0.0, TAU, count)
    phi = rng.uniform(0.0, TAU, count)
    # rejection sampling for area-uniform points
    accept = rng.uniform(0.0, 1.0, count) < (major + minor * np.cos(phi)) / (major + minor)
    while not np.all(accept):
        missing = int(count - accept.sum())
        theta[~accept] = rng.uniform(0.0, TAU, missing)
        phi[~accept] = rng.uniform(0.0, TAU, missing)
        accept[~accept] = rng.uniform(0.0, 1.0, missing) < (
            major + minor * np.cos(phi[~accept])
        ) / (major + minor)
    ring = major + minor * np.cos(phi)
    return np.column_stack([ring * np.cos(theta), ring * np.sin(theta), minor * np.sin(phi)])


def _sample_torus_volume(
    count: int, major: float, minor: float, rng: np.random.Generator
) -> np.ndarray:
    out = np.empty((0, 3), dtype=np.float64)
    outer = major + minor
    while out.shape[0] < count:
        need = count - out.shape[0]
        ntry = max(64, need * 10)
        x = rng.uniform(-outer, outer, ntry)
        y = rng.uniform(-outer, outer, ntry)
        z = rng.uniform(-minor, minor, ntry)
        inside = (np.sqrt(x * x + y * y) - major) ** 2 + z * z <= minor * minor
        out = np.vstack([out, np.column_stack([x[inside], y[inside], z[inside]])])
    return out[:count]


def _sample_torus(inst: ShapeInstance, count: int, rng: np.random.Generator) -> np.ndarray:
    major = inst.size
    minor = max(1e-4, inst.size * inst.ratio)
    if inst.mode == "volume":
        return _sample_torus_volume(count, major, minor, rng)
    return _sample_torus_surface(count, major, minor, rng)


def _sample_ntorus(inst: ShapeInstance, count: int, rng: np.random.Generator) -> np.ndarray:
    if inst.n_param <= 1:
        return _sample_circle(inst, count, rng)
    return _sample_torus(inst, count, rng)


def _sample_cylinder(inst: ShapeInstance, count: int, rng: np.random.Generator) -> np.ndarray:
    radius = inst.size * max(0.2, inst.ratio)
    half_h = inst.size * 0.78
    theta = rng.uniform(0.0, TAU, count)
    if inst.mode == "volume":
        r = radius * np.sqrt(rng.uniform(0.0, 1.0, count))
    else:
        r = np.full(count, radius)
    z = rng.uniform(-half_h, half_h, count)
    return np.column_stack([r * np.cos(theta), r * np.sin(theta), z])


def _sample_trefoil(inst: ShapeInstance, count: int, rng: np.random.Generator) -> np.ndarray:
    t = rng.uniform(0.0, TAU, count)
    scale = inst.size / 3.15
    x = (np.sin(t) + 2.0 * np.sin(2.0 * t)) * scale
    y = (np.cos(t) - 2.0 * np.cos(2.0 * t)) * scale
    z = -np.sin(3.0 * t) * scale
    tube = inst.size * (0.17 if inst.mode == "volume" else 0.1)
    jitter = rng.normal(0.0, tube, size=(count, 3))
    return np.column_stack([x, y, z]) + jitter


def _sample_mobius(inst: ShapeInstance, count: int, rng: np.random.Generator) -> np.ndarray:
    u = rng.uniform(0.0, TAU, count)
    v = rng.uniform(-1.0, 1.0, count)
    R = inst.size * 0.66
    w = inst.size * 0.34
    r = R + v * w * np.cos(u / 2.0)
    x = r * np.cos(u)
    y = r * np.sin(u)
    z = v * w * np.sin(u / 2.0)
    pts = np.column_stack([x, y, z])
    if inst.mode == "volume":
        pts += rng.normal(0.0, inst.size * 0.035, size=(count, 3))
    return pts



def _tube_around_curve(
    curve, count: int, radius: float, rng: np.random.Generator
) -> np.ndarray:
    """Sample the surface of a tube around a closed parametric curve."""
    t = rng.uniform(0.0, TAU, count)
    phi = rng.uniform(0.0, TAU, count)
    eps = 1e-3
    points = np.asarray(curve(t), dtype=np.float64)
    tangent = np.asarray(curve(t + eps), dtype=np.float64) - np.asarray(
        curve(t - eps), dtype=np.float64
    )
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    ref = np.tile(np.array([0.0, 0.0, 1.0]), (count, 1))
    normal = np.cross(tangent, ref)
    bad = np.linalg.norm(normal, axis=1) < 1e-7
    if np.any(bad):
        normal[bad] = np.cross(tangent[bad], np.array([1.0, 0.0, 0.0]))
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    binormal = np.cross(tangent, normal)
    binormal /= np.maximum(np.linalg.norm(binormal, axis=1, keepdims=True), 1e-12)
    return points + radius * (
        np.cos(phi)[:, None] * normal + np.sin(phi)[:, None] * binormal
    )


def _circle_curve(center, e1, e2, radius):
    center = np.asarray(center, dtype=np.float64)
    e1 = np.asarray(e1, dtype=np.float64)
    e2 = np.asarray(e2, dtype=np.float64)

    def curve(t):
        return center + radius * (
            np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2
        )

    return curve


def _sample_linked_tori(inst: ShapeInstance, count: int, rng: np.random.Generator, links: int) -> np.ndarray:
    links = max(2, links)
    radius = inst.size * 0.62
    tube = inst.size * inst.ratio
    counts = [0] * links
    for idx in range(count):
        counts[idx % links] += 1
    pieces = []
    for idx in range(links):
        center = np.array([idx * radius, 0.0, 0.0])
        if idx % 2 == 0:
            curve = _circle_curve(center, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], radius)
        else:
            curve = _circle_curve(center, [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], radius)
        pieces.append(_tube_around_curve(curve, counts[idx], tube, rng))
    return np.vstack(pieces)


def _sample_borromean(inst: ShapeInstance, count: int, rng: np.random.Generator) -> np.ndarray:
    radius = inst.size * 0.58
    tube = inst.size * inst.ratio
    counts = [0, 0, 0]
    for idx in range(count):
        counts[idx % 3] += 1
    curves = [
        _circle_curve([0.0, 0.0, 0.0], [1, 0, 0], [0, 1, 0], radius),
        _circle_curve([radius, 0.0, 0.0], [1, 0, 0], [0, 0, 1], radius),
        _circle_curve([0.0, radius, 0.0], [0, 1, 0], [0, 0, 1], radius),
    ]
    return np.vstack(
        [_tube_around_curve(curve, counts[idx], tube, rng) for idx, curve in enumerate(curves)]
    )


def _sample_pants(inst: ShapeInstance, count: int, rng: np.random.Generator) -> np.ndarray:
    holes = int(np.clip(inst.n_param, 2, 6))
    # Fibonacci directions for the removed spherical caps.
    indices = np.arange(holes) + 0.5
    phi = np.arccos(1.0 - 2.0 * indices / holes)
    theta = pi * (1.0 + 5.0 ** 0.5) * indices
    axes = np.column_stack(
        [np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]
    )
    cap_angle = 0.50 if holes <= 3 else 0.42
    threshold = np.cos(cap_angle)
    accepted = []
    need = count
    for _ in range(80):
        direction = rng.normal(size=(max(need * 5, 64), 3))
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
        keep = np.all(direction @ axes.T < threshold, axis=1)
        if np.any(keep):
            accepted.append(direction[keep])
            need = count - sum(len(part) for part in accepted)
        if need <= 0:
            break
    if not accepted:
        return _sample_sphere(inst, count, rng)
    out = np.vstack(accepted)
    if len(out) < count:
        out = np.vstack([out, out[rng.integers(0, len(out), count - len(out))]])
    return out[:count] * inst.size


def _sample_cylinder_x(
    start: float, end: float, radius: float, count: int, rng: np.random.Generator
) -> np.ndarray:
    theta = rng.uniform(0.0, TAU, count)
    x = rng.uniform(start, end, count)
    return np.column_stack(
        [x, radius * np.cos(theta), radius * np.sin(theta)]
    )


def _sample_genus(inst: ShapeInstance, count: int, rng: np.random.Generator) -> np.ndarray:
    genus = int(np.clip(inst.n_param, 2, 4))
    major = inst.size * 0.50
    minor = inst.size * max(0.16, inst.ratio)
    gap = inst.size * 0.34
    spacing = 2.0 * major + gap
    centers = [(idx - (genus - 1) / 2.0) * spacing for idx in range(genus)]
    parts = []
    for center in centers:
        parts.append(
            _sample_torus_surface(
                max(10, count // (genus + max(1, genus - 1))),
                major,
                minor,
                rng,
            )
            + np.array([center, 0.0, 0.0])
        )
    connector_r = minor * 0.78
    for idx in range(genus - 1):
        left = centers[idx] + major
        right = centers[idx + 1] - major
        parts.append(
            _sample_cylinder_x(
                left,
                right,
                connector_r,
                max(8, count // (2 * genus)),
                rng,
            )
        )
    out = np.vstack(parts)
    if len(out) < count:
        out = np.vstack([out, out[rng.integers(0, len(out), count - len(out))]])
    return out[:count]


def _sample_torusknot(inst: ShapeInstance, count: int, rng: np.random.Generator) -> np.ndarray:
    q = int(np.clip(inst.n_param, 2, 7))
    major = inst.size * 0.68
    minor = inst.size * 0.26
    tube = inst.size * max(0.045, inst.ratio * 0.55)
    curve = lambda t: np.column_stack(
        [
            (major + minor * np.cos(q * t)) * np.cos(2.0 * t),
            (major + minor * np.cos(q * t)) * np.sin(2.0 * t),
            minor * np.sin(q * t),
        ]
    )
    return _tube_around_curve(curve, count, tube, rng)


def sample_instance_points(
    inst: ShapeInstance, count: int, rng: np.random.Generator
) -> np.ndarray:
    if inst.kind == "circle":
        return _sample_circle(inst, count, rng)
    if inst.kind == "sphere":
        return _sample_sphere(inst, count, rng)
    if inst.kind == "torus":
        return _sample_torus(inst, count, rng)
    if inst.kind == "ntorus":
        return _sample_ntorus(inst, count, rng)
    if inst.kind == "cylinder":
        return _sample_cylinder(inst, count, rng)
    if inst.kind == "trefoil":
        return _sample_trefoil(inst, count, rng)
    if inst.kind == "mobius":
        return _sample_mobius(inst, count, rng)
    if inst.kind == "hopf":
        return _sample_linked_tori(inst, count, rng, 2)
    if inst.kind == "chain":
        return _sample_linked_tori(inst, count, rng, int(inst.n_param))
    if inst.kind == "borromean":
        return _sample_borromean(inst, count, rng)
    if inst.kind == "pants":
        return _sample_pants(inst, count, rng)
    if inst.kind == "genus":
        return _sample_genus(inst, count, rng)
    if inst.kind == "torusknot":
        return _sample_torusknot(inst, count, rng)
    return _sample_torus(inst, count, rng)


def _allocate_points(
    instances: list[ShapeInstance], total: int, rng: np.random.Generator
) -> list[int]:
    k = len(instances)
    if k == 0:
        return []
    base = min(12, max(4, total // (k * 2)))
    if base * k > total:
        base = max(1, total // k)
    remaining = max(0, total - base * k)
    weights = np.array(
        [
            (inst.size ** 3 if inst.mode == "volume" else inst.size ** 2)
            * (1.35 if inst.kind in ("trefoil", "mobius") else 1.0)
            for inst in instances
        ],
        dtype=np.float64,
    )
    if weights.sum() <= 0:
        weights = np.ones(k, dtype=np.float64)
    extra = rng.multinomial(remaining, weights / weights.sum())
    counts = [int(base + value) for value in extra]
    while sum(counts) < total:
        counts[int(rng.integers(0, k))] += 1
    while sum(counts) > total and max(counts) > 1:
        idx = int(np.argmax(counts))
        counts[idx] -= 1
    return counts


def _bounding_radius(inst: ShapeInstance, pts: np.ndarray | None = None) -> float:
    if pts is not None and len(pts):
        return float(np.max(np.linalg.norm(pts, axis=1)))
    if inst.kind in ("circle", "ntorus") and (inst.kind == "circle" or inst.n_param <= 1):
        return inst.size * (1.0 + (inst.ratio if inst.mode == "volume" else 0.0))
    if inst.kind in ("torus", "ntorus"):
        return inst.size * (1.0 + inst.ratio)
    if inst.kind == "sphere":
        return inst.size
    if inst.kind == "cylinder":
        return inst.size * 0.98
    if inst.kind == "trefoil":
        return inst.size * 1.42
    if inst.kind == "mobius":
        return inst.size * 1.08
    if inst.kind in ("hopf", "chain", "borromean"):
        return inst.size * 2.2
    if inst.kind == "pants":
        return inst.size
    if inst.kind == "genus":
        return inst.size * (1.2 + 0.55 * max(1, inst.n_param))
    if inst.kind == "torusknot":
        return inst.size * 1.35
    return inst.size


def place_instances(
    instances: list[ShapeInstance],
    radii: list[float],
    rng: np.random.Generator,
    margin: float = 0.18,
) -> None:
    k = len(instances)
    if k == 0:
        return
    if k == 1:
        instances[0].center = np.zeros(3, dtype=np.float64)
        return
    max_r = max(radii)
    cell = 2.0 * max_r * (1.0 + margin)
    dim = max(1, int(ceil(k ** (1.0 / 3.0))))
    while dim ** 3 < k:
        dim += 1
    cells = [(i, j, l) for i in range(dim) for j in range(dim) for l in range(dim)]
    order = rng.permutation(len(cells))[:k]
    for inst, r, cell_idx in zip(instances, radii, order):
        i, j, l = cells[int(cell_idx)]
        center = np.array(
            [
                (i - (dim - 1) / 2.0) * cell,
                (j - (dim - 1) / 2.0) * cell,
                (l - (dim - 1) / 2.0) * cell,
            ],
            dtype=np.float64,
        )
        limit = max(0.0, cell / 2.0 - r - 0.015 * max_r)
        inst.center = center + rng.uniform(-limit, limit, size=3)


def _smooth_warp(
    points: np.ndarray, strength: float, rng: np.random.Generator
) -> np.ndarray:
    if strength <= 0.0 or points.shape[0] == 0:
        return points
    radius = float(np.max(np.linalg.norm(points, axis=1)))
    if radius < 1e-9:
        return points
    normalized = points / radius
    n_comp = int(rng.integers(3, 6))
    lipschitz = 0.44 * float(np.clip(strength, 0.0, 1.0))
    warp = np.zeros_like(normalized)
    for _ in range(n_comp):
        k_dir = _random_axis(rng)
        k_mag = float(rng.uniform(1.3, 3.4))
        k = k_dir * k_mag
        direction = _random_axis(rng)
        amp = (lipschitz / n_comp) / max(k_mag, 1e-6)
        phase = float(rng.uniform(0.0, TAU))
        wave = np.sin(normalized @ k + phase)
        warp += (amp * wave)[:, None] * direction[None, :]
    return (normalized + warp) * radius


def generate_sample(
    cfg: DataConfig, rng: np.random.Generator, augment: bool = True
) -> dict[str, Any]:
    instances = _sample_composition(cfg, rng)
    counts = _allocate_points(instances, cfg.n_points, rng)

    clouds: list[np.ndarray] = []
    radii: list[float] = []
    for inst, count in zip(instances, counts):
        pts = sample_instance_points(inst, max(1, count), rng)
        rot = _random_rotation(rng, cfg.rotate_jitter if augment else 0.0)
        pts = pts @ rot.T
        if augment and cfg.scale_jitter > 0:
            factor = 1.0 + float(rng.uniform(-cfg.scale_jitter, cfg.scale_jitter))
            pts = pts * max(0.2, factor)
        if augment and cfg.stretch > 0:
            # An invertible anisotropic scaling is a homeomorphism: a torus may
            # become long and thin without changing its Betti numbers.
            axis = _random_axis(rng)
            basis = _axis_angle_rotation(axis, float(rng.uniform(0.0, TAU)))
            factor = 1.0 + 2.8 * float(cfg.stretch) * float(rng.uniform(0.25, 1.0))
            inv = 1.0 / sqrt(factor)
            diag = np.diag([factor, inv, inv])
            pts = pts @ (basis @ diag @ basis.T).T
        clouds.append(pts)
        radii.append(_bounding_radius(inst, pts))

    place_instances(instances, radii, rng)
    for inst, pts in zip(instances, clouds):
        pts += inst.center

    points = np.vstack(clouds)
    labels = np.concatenate(
        [np.full(len(pts), idx, dtype=np.int16) for idx, pts in enumerate(clouds)]
    )

    if augment and cfg.rotate_jitter > 0:
        global_rot = _random_rotation(rng, cfg.rotate_jitter)
        points = points @ global_rot.T

    if augment and cfg.deform > 0:
        points = _smooth_warp(points, cfg.deform, rng)

    points -= points.mean(axis=0, keepdims=True)
    norm_radius = float(np.max(np.linalg.norm(points, axis=1)))
    if norm_radius < 1e-9:
        norm_radius = 1.0
    points = points / norm_radius

    if augment and cfg.noise > 0:
        points = points + rng.normal(0.0, cfg.noise * 0.08, size=points.shape)

    betti = np.sum([inst.betti for inst in instances], axis=0).astype(np.float32)
    return {
        "uid": int(next(_SAMPLE_UID)),
        "points": points.astype(np.float32),
        "labels": labels,
        "betti": betti,
        "composition": [inst.public(idx) for idx, inst in enumerate(instances)],
        "instances": len(instances),
        "normalization_radius": norm_radius,
    }
