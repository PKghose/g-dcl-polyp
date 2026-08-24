#!/usr/bin/env python3
"""Reproduce the paper's table structure for segmentation, plus the ablations
that isolate this project's contribution.

Table I  (paper): does self-supervised pretraining help at all?
    no-pretrain | SimCLR | BYOL

Table II (paper): does GAN-based data augmentation improve the representation?
    SimCLR w/o DA | SimCLR w/ DA | BYOL w/o DA | BYOL w/ DA

Table III (ours): does dense correspondence from style-paired GAN samples beat
    instance-level SSL on the same generated data?
    SimCLR w/ DA | G-DCL (dense only) | G-DCL (global + dense)
    | G-DCL + synthetic mask supervision

Table IV (ours): the paper's own claim -- that the benefit grows as labels get
    scarcer -- tested by sweeping the labelled fraction.

Each arm pretrains once, then fine-tunes segmentation over `seg.seeds` and
reports mean +/- std, matching the paper's reporting style.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from gdcl.config import Config
from gdcl.engine.finetune_seg import finetune_segmentation
from gdcl.engine.pretrain import pretrain
from gdcl.metrics import fmt, summarise
from gdcl.utils import get_logger


# --------------------------------------------------------------------------- #
ARMS: List[Dict] = [
    # ---- Table I: is pretraining worth anything? ---------------------- #
    dict(name="no-pretrain", tables=["I", "II", "III"],
         ssl={"method": "none"}, seg={}),
    dict(name="simclr", tables=["I", "II"],
         ssl={"method": "simclr", "use_synthetic": False}, seg={}),
    dict(name="byol", tables=["I", "II"],
         ssl={"method": "byol", "use_synthetic": False}, seg={}),

    # ---- Table II: + GAN data augmentation (the paper's contribution) - #
    dict(name="simclr+DA", tables=["II", "III"],
         ssl={"method": "simclr", "use_synthetic": True}, seg={}),
    dict(name="byol+DA", tables=["II"],
         ssl={"method": "byol", "use_synthetic": True}, seg={}),

    # ---- Table III: dense correspondence (this project) --------------- #
    dict(name="gdcl-dense-only", tables=["III"],
         ssl={"method": "gdcl", "use_synthetic": True,
              "global_weight": 0.0, "dense_weight": 1.0}, seg={}),
    dict(name="gdcl", tables=["III", "III-abl"],
         ssl={"method": "gdcl", "use_synthetic": True,
              "global_weight": 1.0, "dense_weight": 1.0}, seg={}),
    dict(name="gdcl+synthsup", tables=["III"],
         ssl={"method": "gdcl", "use_synthetic": True,
              "global_weight": 1.0, "dense_weight": 1.0},
         seg={"synthetic_supervision": 0.25}),

    # ---- Table III ablations of the dense term ------------------------ #
    dict(name="gdcl-no-boundary", tables=["III-abl"],
         ssl={"method": "gdcl", "use_synthetic": True,
              "boundary_negative_ratio": 0.0}, seg={}),
    dict(name="gdcl-style-split-0", tables=["III-abl"],
         # split=0 resamples every layer: the two views no longer share
         # layout, so the dense positives are wrong by construction.  This is
         # the control that shows the gain comes from correspondence and not
         # from "more GAN images".
         ssl={"method": "gdcl", "use_synthetic": True, "style_split": 0},
         seg={}),
]


# --------------------------------------------------------------------------- #
def run_arm(base: Config, arm: Dict, gan_ckpt: Optional[str],
            bank: Optional[str], log) -> Dict:
    cfg = Config.from_dict(copy.deepcopy(base.to_dict()))
    for k, v in arm.get("ssl", {}).items():
        setattr(cfg.ssl, k, v)
    for k, v in arm.get("seg", {}).items():
        setattr(cfg.seg, k, v)
    for k, v in arm.get("data", {}).items():
        setattr(cfg.data, k, v)
    cfg.run_name = f"{base.run_name}/{arm['name']}"

    log.info(f"=== arm {arm['name']} "
             f"(table{'s' if len(arm['tables']) > 1 else ''} "
             f"{', '.join(arm['tables'])}) ===")
    encoder_ckpt = None
    if cfg.ssl.method != "none":
        encoder_ckpt = pretrain(cfg, gan_ckpt, bank, seed=0)

    runs = []
    for seed in cfg.seg.seeds:
        res = finetune_segmentation(cfg, str(encoder_ckpt) if encoder_ckpt
                                    else None, bank, seed=seed)
        runs.append(res)
        log.info(f"  seed {seed}: dice {res['dice']:.4f} iou {res['iou']:.4f}")

    stats = summarise(runs, ["dice", "iou", "precision", "recall",
                             "dice_dataset", "val_dice"])
    log.info(f"  --> dice {fmt(stats['dice'])} | iou {fmt(stats['iou'])}")
    return {"arm": arm["name"], "tables": list(arm["tables"]), "stats": stats,
            "runs": runs, "config": cfg.to_dict()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--gan", default=None, help="gan.pt (needed for gdcl arms)")
    ap.add_argument("--bank", default=None, help="synthetic bank .npz")
    ap.add_argument("--arms", nargs="*", default=None,
                    help="subset of arm names to run")
    ap.add_argument("--label-fractions", nargs="*", type=float, default=None,
                    help="Table IV sweep, e.g. 0.05 0.1 0.25 0.5 1.0")
    ap.add_argument("--sweep-arms", nargs="*",
                    default=["no-pretrain", "simclr+DA", "gdcl"],
                    help="arms to include in the label-fraction sweep")
    ap.add_argument("--out", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()

    base = Config.load(args.config)
    if args.set:
        base.override({k: yaml.safe_load(v)
                       for k, v in (s.split("=", 1) for s in args.set)})
    out_path = Path(args.out or (base.run_dir / "ablation.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log = get_logger("gdcl.ablation", out_path.parent / "ablation.log")

    arms = ARMS if not args.arms else [a for a in ARMS if a["name"] in args.arms]
    if args.arms:
        unknown = set(args.arms) - {a["name"] for a in ARMS}
        if unknown:
            raise SystemExit(f"unknown arm(s): {sorted(unknown)}")

    results = []
    for arm in arms:
        if arm["ssl"].get("method") == "gdcl" and not args.gan:
            log.info(f"skipping {arm['name']}: needs --gan")
            continue
        if arm["ssl"].get("use_synthetic") and not args.bank:
            log.info(f"skipping {arm['name']}: needs --bank")
            continue
        results.append(run_arm(base, arm, args.gan, args.bank, log))
        out_path.write_text(json.dumps(results, indent=2))

    # ---- Table IV: label-efficiency sweep ---------------------------- #
    if args.label_fractions:
        for frac in args.label_fractions:
            for name in args.sweep_arms:
                arm = next((a for a in ARMS if a["name"] == name), None)
                if arm is None:
                    log.info(f"skipping unknown sweep arm {name}")
                    continue
                if arm["ssl"].get("method") == "gdcl" and not args.gan:
                    continue
                if arm["ssl"].get("use_synthetic") and not args.bank:
                    continue
                a = copy.deepcopy(arm)
                a["name"] = f"{name}@{frac}"
                a["tables"] = ["IV"]
                a["data"] = {"label_fraction": frac}
                results.append(run_arm(base, a, args.gan, args.bank, log))
                out_path.write_text(json.dumps(results, indent=2))

    print_tables(results, log)
    log.info(f"wrote {out_path}")


def print_tables(results: List[Dict], log) -> None:
    by_table: Dict[str, List[Dict]] = {}
    for r in results:
        for t in r["tables"]:
            by_table.setdefault(t, []).append(r)
    for table, rows in by_table.items():
        log.info("")
        log.info(f"--- Table {table} (test split, mean +/- std over seeds) ---")
        log.info(f"{'arm':<24} {'Dice':>18} {'IoU':>18}")
        for r in rows:
            log.info(f"{r['arm']:<24} {fmt(r['stats']['dice']):>18} "
                     f"{fmt(r['stats']['iou']):>18}")


if __name__ == "__main__":
    main()
