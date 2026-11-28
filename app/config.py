from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ShapeKind = Literal[
    "circle", "sphere", "torus", "ntorus", "cylinder", "trefoil", "mobius",
    "hopf", "chain", "borromean", "pants", "genus", "torusknot",
]
ShapeMode = Literal["surface", "volume"]
Activation = Literal["relu", "leaky_relu", "tanh", "gelu", "silu", "sigmoid", "sin"]
Optimizer = Literal["adam", "adamw", "sgd"]
LossKind = Literal["mse", "huber"]

ACTIVATIONS: tuple[str, ...] = ("relu", "leaky_relu", "tanh", "gelu", "silu", "sigmoid", "sin")
SHAPE_KINDS: tuple[str, ...] = ("circle", "sphere", "torus", "ntorus", "cylinder", "trefoil", "mobius")


class ShapeRow(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: ShapeKind = "torus"
    count_min: int = Field(1, ge=0, le=64)
    count_max: int = Field(1, ge=0, le=64)
    size_min: float = Field(0.6, gt=0.01, le=100.0)
    size_max: float = Field(1.0, gt=0.01, le=100.0)
    mode: ShapeMode = "surface"
    n: int = Field(2, ge=1, le=7, description="Parameter n (n-Torus, Kettenglieder, Genus, Löcher, Torusknoten-q)")
    n_min: int | None = Field(None, ge=1, le=7)
    n_max: int | None = Field(None, ge=1, le=7)

    @model_validator(mode="after")
    def _ordered(self) -> "ShapeRow":
        if self.count_max < self.count_min:
            raise ValueError("count_max muss >= count_min sein")
        if self.size_max < self.size_min:
            raise ValueError("size_max muss >= size_min sein")
        if self.n_min is None:
            self.n_min = int(self.n)
        if self.n_max is None:
            self.n_max = int(self.n)
        if self.n_max < self.n_min:
            raise ValueError("n_max muss >= n_min sein")
        self.n = int(self.n_max)
        return self


def _default_composition() -> list[ShapeRow]:
    return [ShapeRow(type="torus", count_min=1, count_max=1, size_min=0.7, size_max=1.0)]


class DataConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    composition: list[ShapeRow] = Field(default_factory=_default_composition, max_length=16)
    auto_mix: bool = False
    n_points: int = Field(128, ge=32, le=4096)
    dataset_size: int = Field(200, ge=1, le=512)
    new_ratio: float = Field(0.2, ge=0.0, le=1.0)
    refresh_rate: float = Field(0.01, ge=0.0, le=0.5)
    noise: float = Field(0.0, ge=0.0, le=0.3)
    deform: float = Field(0.0, ge=0.0, le=1.0)
    stretch: float = Field(0.0, ge=0.0, le=1.0)
    rotate_jitter: float = Field(1.0, ge=0.0, le=1.0)
    scale_jitter: float = Field(0.15, ge=0.0, le=1.0)
    seed: int = Field(7, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def _sane_composition(self) -> "DataConfig":
        max_instances = max(1, self.n_points // 8)
        if not self.composition:
            self.composition = _default_composition()
        if not self.auto_mix:
            total_max = sum(row.count_max for row in self.composition)
            if total_max == 0:
                raise ValueError("Mindestens eine Form muss erzeugt werden")
            if total_max > max_instances:
                raise ValueError(
                    f"Zu viele Instanzen ({total_max}) für {self.n_points} Punkte "
                    f"(maximal {max_instances})"
                )
        return self


class NetConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    encoder: Literal["deepsets", "flatten"] = "deepsets"
    encoder_width: int = Field(64, ge=8, le=512)
    arch_mode: Literal["range", "manual"] = "manual"
    layers_min: int = Field(2, ge=0, le=6)
    layers_max: int = Field(3, ge=0, le=6)
    width_min: int = Field(64, ge=8, le=2048)
    width_max: int = Field(256, ge=8, le=2048)
    manual_widths: list[int] = Field(default_factory=lambda: [256, 128, 64], max_length=8)
    layer_activations: list[Activation] = Field(default_factory=list, max_length=8)
    activation: Activation = "relu"

    @model_validator(mode="after")
    def _ordered(self) -> "NetConfig":
        if self.layers_max < self.layers_min:
            raise ValueError("layers_max muss >= layers_min sein")
        if self.width_max < self.width_min:
            raise ValueError("width_max muss >= width_min sein")
        for width in self.manual_widths:
            if not 8 <= width <= 4096:
                raise ValueError("Manuelle Breiten müssen zwischen 8 und 4096 liegen")
        return self


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    optimizer: Optimizer = "adam"
    lr: float = Field(1e-3, gt=0.0, le=1.0)
    batch_size: int = Field(32, ge=1, le=512)
    loss: LossKind = "mse"
    val_every: int = Field(25, ge=1, le=2000)
    val_size: int = Field(32, ge=16, le=2048)
    val_augment: bool = True
    steps_per_sec: float = Field(0.0, ge=0.0, le=2000.0)
    weight_decay: float = Field(0.0, ge=0.0, le=0.1)
    grad_clip: float = Field(1.0, ge=0.0, le=100.0)


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    data: DataConfig = Field(default_factory=DataConfig)
    net: NetConfig = Field(default_factory=NetConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)

    @property
    def input_dim(self) -> int:
        return self.data.n_points * 3

    @property
    def output_dim(self) -> int:
        return 3
