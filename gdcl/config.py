"""Configuration objects for the G-DCL pipeline.

A single YAML file describes a dataset + the four stages (GAN, synthesis, SSL
pretraining, segmentation fine-tuning).  Everything is a plain dataclass so it
can be constructed in Python, in a notebook, or from YAML without magic.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
@dataclass
class DataConfig:
    name: str = "polyp"                   # "polyp" | "strawberry"
    root: str = "data/polyp"
    image_size: int = 256                 # working resolution for segmentation
    ssl_size: int = 96                     # paper: SimCLR views are 96x96
    gan_size: int = 128                    # GAN synthesis resolution
    num_classes: int = 1                   # 1 => binary (sigmoid); >1 => softmax
    # polyp layout
    image_dirname: str = "Original"
    mask_dirname: str = "GT"
    # strawberry layout (YOLO-seg polygons)
    yolo_images_dirname: str = "images"
    yolo_labels_dirname: str = "labels"
    class_names: List[str] = field(default_factory=lambda: ["polyp"])
    mask_threshold: int = 127              # GT pngs are near-binary w/ AA fringes
    # fraction of the *labelled* training set used for segmentation fine-tuning.
    # The paper's core claim is that generative pretraining pays off most when
    # labels are scarce, so this is a first-class knob.
    label_fraction: float = 1.0
    label_seed: int = 0


# --------------------------------------------------------------------------- #
# stage 1 - GAN
# --------------------------------------------------------------------------- #
@dataclass
class GANConfig:
    arch: str = "stylegan2"               # "stylegan2" | "dcgan"
    z_dim: int = 512
    w_dim: int = 512
    mapping_layers: int = 8
    channel_base: int = 16384
    channel_max: int = 256
    # 4 channels = RGB + mask.  This is what makes the synthetic samples usable
    # as *supervision*, not just as unlabelled pixels.
    joint_mask: bool = True
    batch_size: int = 16
    lr: float = 0.002
    beta1: float = 0.0
    beta2: float = 0.99
    total_kimg: int = 800                 # ~ thousands of real images shown to D
    r1_gamma: float = 1.0
    ema_kimg: float = 10.0
    style_mixing_prob: float = 0.9
    # adaptive discriminator augmentation - essential at 428 images
    ada: bool = True
    ada_target: float = 0.6
    ada_interval: int = 4
    ada_kimg: float = 100.0
    log_every_kimg: int = 20
    snapshot_kimg: int = 100


# --------------------------------------------------------------------------- #
# stage 1b - synthesis + curation
# --------------------------------------------------------------------------- #
@dataclass
class SynthConfig:
    num_samples: int = 5000
    truncation_psi: float = 0.8
    batch_size: int = 32
    curate: bool = True
    # keep only samples whose pseudo-mask looks like a real lesion mask
    min_area: Optional[float] = None       # None => inferred from real masks (1st pct)
    max_area: Optional[float] = None       # None => inferred from real masks (99th pct)
    max_components: int = 2
    min_component_area: float = 0.002
    # discriminator realism percentile to keep (0.0 keeps everything)
    d_score_keep: float = 0.7
    mask_threshold: float = 0.0            # mask channel lives in [-1, 1]


# --------------------------------------------------------------------------- #
# stage 2 - self-supervised pretraining
# --------------------------------------------------------------------------- #
@dataclass
class SSLConfig:
    method: str = "gdcl"                  # "none"|"simclr"|"byol"|"gdcl"
    backbone: str = "resnet18"
    epochs: int = 200
    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 1e-6
    proj_dim: int = 128
    proj_hidden: int = 512
    temperature: float = 0.5              # global NT-Xent
    byol_tau: float = 0.996
    # ---- G-DCL specific ---------------------------------------------------- #
    use_synthetic: bool = True            # paper's "w/ DA": real + generated
    dense_weight: float = 1.0             # weight on the dense correspondence loss
    global_weight: float = 1.0            # weight on the instance-level loss
    dense_temperature: float = 0.2
    dense_points: int = 64                # sampled correspondences per image
    dense_dim: int = 64                   # dense projector output dim
    dense_feature_stride: int = 8         # which encoder stage feeds the dense head
    boundary_negative_ratio: float = 0.5  # share of negatives mined near boundaries
    # negatives closer than this (in feature-map cells) share most of their
    # receptive field with the positive, so they are dropped from the denominator
    dense_exclude_radius: float = 1.5
    # Style-layer perturbation.  Layers acting below `style_split_res` are
    # shared between the two views (they carry pose, shape and layout); layers
    # acting at or above it are resampled (they carry colour scheme and
    # micro-texture).  64 keeps everything up to 32x32 fixed, which is what
    # preserves pixel correspondence.  `style_split` overrides this with a raw
    # index into the w+ stack when you want to sweep it directly.
    style_split_res: int = 64
    style_split: Optional[int] = None
    style_pair_prob: float = 1.0          # prob. a synthetic item yields a style pair
    # Precomputed style-pair bank. Generating pairs inside the loop runs the
    # frozen generator twice per step and dominates wall-clock; drawing them
    # once and reusing them is the same reuse regime as the unlabelled image
    # pool. 0 disables banking and generates on the fly.
    style_bank_size: int = 0
    num_workers: int = 4
    log_every: int = 20


# --------------------------------------------------------------------------- #
# stage 3 - segmentation
# --------------------------------------------------------------------------- #
@dataclass
class SegConfig:
    decoder_channels: List[int] = field(
        default_factory=lambda: [256, 128, 64, 32, 16])
    epochs: int = 100
    batch_size: int = 8
    lr: float = 1e-4
    encoder_lr_mult: float = 0.1          # smaller LR for the pretrained trunk
    weight_decay: float = 1e-4
    freeze_encoder: bool = False          # True reproduces the paper's frozen probe
    bce_weight: float = 0.5
    dice_weight: float = 0.5
    synthetic_supervision: float = 0.0    # fraction of each batch drawn from
                                          # GAN (image, pseudo-mask) pairs
    amp: bool = True
    num_workers: int = 4
    early_stop_patience: int = 25
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])


@dataclass
class Config:
    run_name: str = "gdcl-polyp"
    out_dir: str = "runs"
    device: str = "cuda"
    data: DataConfig = field(default_factory=DataConfig)
    gan: GANConfig = field(default_factory=GANConfig)
    synth: SynthConfig = field(default_factory=SynthConfig)
    ssl: SSLConfig = field(default_factory=SSLConfig)
    seg: SegConfig = field(default_factory=SegConfig)

    # ------------------------------------------------------------------ #
    @property
    def run_dir(self) -> Path:
        return Path(self.out_dir) / self.run_name

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))

    # ------------------------------------------------------------------ #
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Config":
        d = dict(d or {})
        sub = {
            "data": DataConfig,
            "gan": GANConfig,
            "synth": SynthConfig,
            "ssl": SSLConfig,
            "seg": SegConfig,
        }
        kwargs: Dict[str, Any] = {}
        for key, klass in sub.items():
            kwargs[key] = _build(klass, d.pop(key, None))
        for k in list(d):
            if k not in {f.name for f in dataclasses.fields(cls)}:
                raise KeyError(f"unknown top-level config key: {k!r}")
        kwargs.update(d)
        return cls(**kwargs)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        with open(path) as fh:
            return cls.from_dict(yaml.safe_load(fh))

    def override(self, dotted: Dict[str, Any]) -> "Config":
        """Apply {"ssl.method": "byol", "seg.epochs": 10} style overrides."""
        for key, value in dotted.items():
            obj: Any = self
            *parents, leaf = key.split(".")
            for p in parents:
                obj = getattr(obj, p)
            if not hasattr(obj, leaf):
                raise KeyError(f"unknown config key: {key!r}")
            setattr(obj, leaf, value)
        return self


def _build(klass, d):
    if d is None:
        return klass()
    if isinstance(d, klass):
        return d
    known = {f.name for f in dataclasses.fields(klass)}
    unknown = set(d) - known
    if unknown:
        raise KeyError(f"unknown keys for {klass.__name__}: {sorted(unknown)}")
    return klass(**d)
