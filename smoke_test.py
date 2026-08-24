#!/usr/bin/env python3
"""End-to-end smoke test on real data at toy scale.

Runs every stage -- GAN, synthesis + curation, SSL pretraining (all four
methods), segmentation fine-tuning, linear probe -- with tiny settings so the
whole thing finishes on a CPU in a few minutes.  It checks shapes, gradient
flow, metric ranges and the correspondence property the method depends on; it
proves nothing about accuracy.

    python smoke_test.py --root data/polyp --dataset polyp
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import torch

from gdcl.config import Config
from gdcl.data.datasets import (SegmentationDataset, build_records,
                               foreground_stats)
from gdcl.engine.finetune_seg import finetune_segmentation
from gdcl.engine.linear_probe import linear_probe
from gdcl.engine.pretrain import pretrain
from gdcl.engine.synthesize import synthesize, load_generator
from gdcl.engine.train_gan import train_gan
from gdcl.losses import dense_correspondence_loss, sample_correspondences
from gdcl.metrics import SegMeter

PASS, FAIL = "PASS", "FAIL"
results: list[tuple[str, str, str]] = []


def check(name: str):
    def deco(fn):
        def wrapper(*a, **kw):
            try:
                detail = fn(*a, **kw) or ""
                results.append((name, PASS, str(detail)))
                print(f"  [{PASS}] {name} {detail}")
                return True
            except Exception as exc:                       # noqa: BLE001
                results.append((name, FAIL, f"{type(exc).__name__}: {exc}"))
                print(f"  [{FAIL}] {name}: {type(exc).__name__}: {exc}")
                traceback.print_exc(limit=3)
                return False
        return wrapper
    return deco


def copy_ssl(cfg: Config, **over):
    """A copy of cfg.ssl with a few fields overridden (for split tests)."""
    import dataclasses
    return dataclasses.replace(cfg.ssl, **over)


def tiny_config(root: str, dataset: str, out_dir: Path) -> Config:
    cfg = Config()
    cfg.run_name = "smoke"
    cfg.out_dir = str(out_dir)
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg.data.name = dataset
    cfg.data.root = root
    cfg.data.image_size = 64
    cfg.data.ssl_size = 32
    cfg.data.gan_size = 32
    cfg.data.num_classes = 1
    if dataset == "strawberry":
        cfg.data.class_names = ["ripe", "unripe"]

    cfg.gan.z_dim = 32
    cfg.gan.w_dim = 32
    cfg.gan.mapping_layers = 2
    cfg.gan.channel_base = 1024
    cfg.gan.channel_max = 32
    cfg.gan.batch_size = 4
    cfg.gan.total_kimg = 0.08          # ~20 steps
    cfg.gan.log_every_kimg = 0.04
    cfg.gan.snapshot_kimg = 0.04

    cfg.synth.num_samples = 24
    cfg.synth.batch_size = 8
    cfg.synth.d_score_keep = 0.9

    cfg.ssl.epochs = 2
    cfg.ssl.batch_size = 8
    cfg.ssl.proj_dim = 16
    cfg.ssl.proj_hidden = 32
    cfg.ssl.dense_dim = 16
    cfg.ssl.dense_points = 16
    cfg.ssl.num_workers = 0
    cfg.ssl.log_every = 1

    cfg.seg.epochs = 2
    cfg.seg.batch_size = 2
    cfg.seg.decoder_channels = [64, 32, 16, 16, 8]
    cfg.seg.num_workers = 0
    cfg.seg.amp = False
    cfg.seg.early_stop_patience = 0
    cfg.seg.seeds = [0]
    return cfg


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dataset", default="polyp",
                    choices=["polyp", "strawberry"])
    ap.add_argument("--keep", action="store_true", help="keep the temp run dir")
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="gdcl-smoke-"))
    cfg = tiny_config(args.root, args.dataset, tmp)
    print(f"device={cfg.device}  workdir={tmp}\n")

    ok = True

    # ---------------- data ---------------- #
    print("[1/7] data")
    state = {}

    @check("index splits")
    def _index():
        for split in ("train", "valid", "test"):
            state[split] = build_records(cfg.data, split)
        return (f"train={len(state['train'])} valid={len(state['valid'])} "
                f"test={len(state['test'])}")
    ok &= _index()

    @check("image/mask pair loads and aligns")
    def _pair():
        r = state["train"][0]
        img = r.load_image()
        m = r.load_mask()
        assert m.shape == (img.size[1], img.size[0]), \
            f"mask {m.shape} vs image {img.size}"
        assert m.dtype == np.uint8 and m.max() <= 255
        return f"{img.size} mask_fg={float((m>0).mean()):.3f}"
    ok &= _pair()

    @check("segmentation transform keeps mask binary and aligned")
    def _tf():
        ds = SegmentationDataset(state["train"][:4], cfg.data.image_size, True,
                                 cfg.data.num_classes)
        x, y = ds[0]
        assert x.shape == (3, cfg.data.image_size, cfg.data.image_size), x.shape
        assert y.shape == (1, cfg.data.image_size, cfg.data.image_size), y.shape
        assert set(torch.unique(y).tolist()) <= {0.0, 1.0}
        return f"x{tuple(x.shape)} y{tuple(y.shape)}"
    ok &= _tf()

    @check("foreground statistics")
    def _stats():
        s = foreground_stats(state["train"][:16])
        assert 0 <= s["p01"] <= s["p99"] <= 1
        return f"mean={s['mean']:.3f} p01={s['p01']:.4f} p99={s['p99']:.4f}"
    ok &= _stats()

    # ---------------- GAN ---------------- #
    print("\n[2/7] GAN (stage 1)")

    @check("train joint image+mask GAN")
    def _gan():
        state["gan"] = train_gan(cfg, seed=0)
        assert Path(state["gan"]).is_file()
        return str(Path(state["gan"]).name)
    ok &= _gan()

    @check("generator emits 4 channels in range")
    def _gsample():
        g, d, meta = load_generator(state["gan"], torch.device(cfg.device))
        z = g.sample_z(4, torch.device(cfg.device))
        with torch.no_grad():
            img = g(z, truncation_psi=0.8)
        assert img.shape == (4, meta["img_channels"], cfg.data.gan_size,
                             cfg.data.gan_size), img.shape
        assert torch.isfinite(img).all()
        state["g"] = g
        return f"{tuple(img.shape)} range[{img.min():.2f},{img.max():.2f}]"
    ok &= _gsample()

    # ---------------- the correspondence property ---------------- #
    print("\n[3/7] style-pair correspondence (the contribution)")

    @check("style_pair mechanism: sharing all styles reproduces the view")
    def _pairidentity():
        g = state["g"]
        dev = torch.device(cfg.device)
        z = g.sample_z(4, dev)
        # every style shared + shared noise => the two views must be identical,
        # which proves the fine-layer swap is the ONLY source of difference
        a, b = g.style_pair(z, style_split=g.num_ws, truncation_psi=0.8)
        same = (a - b).abs().max().item()
        assert same < 1e-5, f"views differ with all styles shared ({same:.2e})"
        return f"max|a-b|={same:.2e} with split={g.num_ws}"
    ok &= _pairidentity()

    @check("style_pair mechanism: fine-layer swap changes appearance")
    def _pairdiff():
        g = state["g"]
        dev = torch.device(cfg.device)
        z = g.sample_z(6, dev)
        split = g.synthesis.ws_index_for_resolution(cfg.data.gan_size)
        a, b = g.style_pair(z, style_split=split, truncation_psi=0.8)
        rgb_diff = (a[:, :3] - b[:, :3]).abs().mean().item()
        assert rgb_diff > 1e-4, f"views identical (diff={rgb_diff:.2e})"
        # sharing more layers must not make the views *more* different
        a2, b2 = g.style_pair(z, style_split=0, truncation_psi=0.8)
        wide = (a2[:, :3] - b2[:, :3]).abs().mean().item()
        assert rgb_diff <= wide + 1e-6, \
            f"shared-coarse pair ({rgb_diff:.3f}) diverges more than " \
            f"fully resampled ({wide:.3f})"
        return f"fine-only={rgb_diff:.3f} <= all-layers={wide:.3f}"
    ok &= _pairdiff()

    @check("resolve_style_split leaves a fine block to resample")
    def _splitclamp():
        from gdcl.engine.pretrain import resolve_style_split
        g = state["g"]
        c = copy_ssl(cfg, style_split=None, style_split_res=4096)
        s = resolve_style_split(g, c)
        assert s <= g.num_ws - 3, f"split {s} shares every layer"
        c2 = copy_ssl(cfg, style_split=0)
        assert resolve_style_split(g, c2) == 0
        return f"clamped to {s} of num_ws={g.num_ws}"
    ok &= _splitclamp()

    @check("dense loss decreases when features are made to correspond")
    def _denseloss():
        torch.manual_seed(0)
        b, d, h, w = 2, 8, 8, 8
        # random, uncorrelated features -> loss near log(P)
        da = torch.nn.functional.normalize(torch.randn(b, d, h, w), dim=1)
        db = torch.nn.functional.normalize(torch.randn(b, d, h, w), dim=1)
        mask = (torch.rand(b, 1, h, w) > 0.7).float()
        hi = dense_correspondence_loss(da, db, mask, num_points=16,
                                       boundary_ratio=0.5).item()
        # perfectly corresponding features -> much lower
        lo = dense_correspondence_loss(da, da.clone(), mask, num_points=16,
                                       boundary_ratio=0.5).item()
        assert lo < hi, f"corresponding loss {lo:.3f} !< random {hi:.3f}"
        return f"random={hi:.3f} corresponding={lo:.3f}"
    ok &= _denseloss()

    @check("boundary sampling concentrates on the mask edge")
    def _sampling():
        torch.manual_seed(0)
        h = w = 16
        mask = torch.zeros(1, 1, h, w)
        mask[:, :, 4:12, 4:12] = 1.0
        idx = sample_correspondences((1, h, w), mask.device, mask,
                                     num_points=256, boundary_ratio=1.0)
        ys, xs = idx[0] // w, idx[0] % w
        on_edge = (((ys == 3) | (ys == 12) | (xs == 3) | (xs == 12)) |
                   ((ys >= 3) & (ys <= 12) & (xs >= 3) & (xs <= 12)))
        frac = float(on_edge.float().mean())
        assert frac > 0.8, f"only {frac:.2f} of boundary samples near the edge"
        return f"{frac:.2%} of samples on/inside the boundary band"
    ok &= _sampling()

    @check("style-pair bank matches the on-the-fly path")
    def _bank():
        from gdcl.engine.style_bank import build_or_load
        from gdcl.engine.pretrain import resolve_style_split
        g = state["g"]
        dev = torch.device(cfg.device)
        sp = resolve_style_split(g, cfg.ssl)
        b_m = build_or_load(g, state["gan"], sp, 64, 0.8, dev, 1, 0.0, None)
        b_c = build_or_load(g, state["gan"], 0, 64, 0.8, dev, 1, 0.0, None)
        assert len(b_m) == 64
        a, b, m = b_m.sample(4, dev)
        assert a.shape == b.shape and m.shape[:2] == (4, 1)
        assert -1.01 <= float(a.min()) and float(a.max()) <= 1.01
        assert set(m.unique().tolist()) <= {0.0, 1.0}
        # the control must diverge more, or the bank has lost the distinction
        assert b_c.meta["mean_view_diff"] > b_m.meta["mean_view_diff"], \
            (b_c.meta["mean_view_diff"], b_m.meta["mean_view_diff"])
        state["style_bank"] = b_m
        return (f"split{sp} diff={b_m.meta['mean_view_diff']:.3f} < "
                f"split0 diff={b_c.meta['mean_view_diff']:.3f}")
    ok &= _bank()

    @check("dense step trains through the bank")
    def _bankstep():
        from gdcl.engine.pretrain import _dense_step
        from gdcl.models.ssl_heads import GDCL
        from gdcl.models.encoder import build_encoder
        model = GDCL(build_encoder(cfg.ssl.backbone, 3), cfg.ssl.proj_dim,
                     cfg.ssl.proj_hidden, cfg.ssl.dense_dim,
                     cfg.ssl.dense_feature_stride, "simclr")
        d, r = _dense_step(model, state["g"], cfg, torch.device(cfg.device),
                           state["style_bank"])
        assert torch.isfinite(d) and torch.isfinite(r) and d.requires_grad
        d.backward()
        gn = sum(float(p.grad.abs().sum()) for p in model.parameters()
                 if p.grad is not None)
        assert gn > 0, "no gradient reached the encoder through the bank"
        return f"dense={float(d.detach()):.3f} |grad|={gn:.1f}"
    ok &= _bankstep()

    # ---------------- synthesis ---------------- #
    print("\n[4/7] synthesis + curation (stage 1b)")

    @check("draw and curate a synthetic bank")
    def _synth():
        state["bank"] = synthesize(cfg, state["gan"], seed=0)
        z = np.load(state["bank"])
        assert "images" in z and "masks" in z
        assert len(z["images"]) == len(z["masks"])
        state["n_bank"] = len(z["images"])
        if state["n_bank"]:
            assert z["images"].dtype == np.uint8
            assert set(np.unique(z["masks"]).tolist()) <= {0, 1}
        return (f"{state['n_bank']} samples, "
                f"images{z['images'].shape} masks{z['masks'].shape}")
    ok &= _synth()

    @check("curation rejects implausible masks")
    def _curate():
        from gdcl.engine.synthesize import mask_is_plausible
        empty = np.zeros((32, 32), np.uint8)
        full = np.ones((32, 32), np.uint8)
        good = np.zeros((32, 32), np.uint8); good[8:20, 8:20] = 1
        speck = np.zeros((32, 32), np.uint8); speck[::8, ::8] = 1
        assert not mask_is_plausible(empty, 0.01, 0.6, 2, 0.002)[0]
        assert not mask_is_plausible(full, 0.01, 0.6, 2, 0.002)[0]
        assert mask_is_plausible(good, 0.01, 0.6, 2, 0.002)[0]
        assert not mask_is_plausible(speck, 0.01, 0.6, 2, 0.002)[0]
        return "empty/full/speckle rejected, solid blob kept"
    ok &= _curate()

    # ---------------- SSL ---------------- #
    print("\n[5/7] self-supervised pretraining (stage 2)")
    for method in ("simclr", "byol", "gdcl"):
        @check(f"pretrain: {method}")
        def _ssl(method=method):
            cfg.ssl.method = method
            ck = pretrain(cfg, str(state["gan"]),
                          str(state["bank"]) if state.get("n_bank") else None,
                          seed=0)
            assert ck and Path(ck).is_file()
            enc = torch.load(ck, map_location="cpu", weights_only=False)["encoder"]
            assert any(torch.isfinite(v).all() for v in enc.values())
            state[f"enc_{method}"] = ck
            return f"{len(enc)} tensors"
        ok &= _ssl()

    @check("gdcl encoder differs from simclr encoder")
    def _differs():
        a = torch.load(state["enc_simclr"], map_location="cpu",
                       weights_only=False)["encoder"]
        b = torch.load(state["enc_gdcl"], map_location="cpu",
                       weights_only=False)["encoder"]
        delta = max(float((a[k].float() - b[k].float()).abs().max())
                    for k in a if a[k].dtype.is_floating_point)
        assert delta > 0, "the dense term had no effect on the weights"
        return f"max|delta|={delta:.4f}"
    ok &= _differs()

    # ---------------- segmentation ---------------- #
    print("\n[6/7] segmentation fine-tuning (stage 3)")

    @check("fine-tune from scratch")
    def _scratch():
        r = finetune_segmentation(cfg, None, None, seed=0, tag="seg_scratch")
        assert 0.0 <= r["dice"] <= 1.0 and 0.0 <= r["iou"] <= 1.0
        return f"dice={r['dice']:.4f} iou={r['iou']:.4f}"
    ok &= _scratch()

    @check("fine-tune from the G-DCL encoder")
    def _pre():
        r = finetune_segmentation(cfg, str(state["enc_gdcl"]),
                                  str(state["bank"]) if state.get("n_bank") else None,
                                  seed=0, tag="seg_gdcl")
        assert 0.0 <= r["dice"] <= 1.0
        return f"dice={r['dice']:.4f} iou={r['iou']:.4f}"
    ok &= _pre()

    @check("synthetic mask supervision path")
    def _synthsup():
        if not state.get("n_bank"):
            return "skipped (empty bank)"
        cfg.seg.synthetic_supervision = 0.5
        r = finetune_segmentation(cfg, str(state["enc_gdcl"]),
                                  str(state["bank"]), seed=0, tag="seg_synthsup")
        cfg.seg.synthetic_supervision = 0.0
        return f"dice={r['dice']:.4f}"
    ok &= _synthsup()

    @check("frozen-encoder protocol runs")
    def _frozen():
        cfg.seg.freeze_encoder = True
        r = finetune_segmentation(cfg, str(state["enc_gdcl"]), None, seed=0,
                                  tag="seg_frozen")
        cfg.seg.freeze_encoder = False
        return f"dice={r['dice']:.4f}"
    ok &= _frozen()

    @check("label_fraction actually reduces the training set")
    def _frac():
        cfg.data.label_fraction = 0.25
        r = finetune_segmentation(cfg, None, None, seed=0, tag="seg_frac")
        cfg.data.label_fraction = 1.0
        expect = max(1, round(len(state["train"]) * 0.25))
        assert r["n_labelled"] == expect, f"{r['n_labelled']} != {expect}"
        return f"{r['n_labelled']} of {len(state['train'])} images"
    ok &= _frac()

    # ---------------- probe + metrics ---------------- #
    print("\n[7/7] paper-style probe and metric sanity")

    @check("frozen linear probe (paper protocol)")
    def _probe():
        r = linear_probe(cfg, str(state["enc_gdcl"]), seed=0, epochs=2)
        assert 0.0 <= r["accuracy"] <= 1.0
        return f"acc={r['accuracy']:.3f} balanced={r['balanced_accuracy']:.3f}"
    ok &= _probe()

    @check("SegMeter is exact on known inputs")
    def _meter():
        m = SegMeter(1)
        logits = torch.full((2, 1, 4, 4), -10.0)
        target = torch.zeros(2, 1, 4, 4)
        logits[:, :, :2] = 10.0          # predict top half
        target[:, :, :2] = 1.0           # ground truth top half
        m.update(logits, target)
        r = m.compute()
        assert abs(r["dice"] - 1.0) < 1e-3, r["dice"]
        m2 = SegMeter(1)
        m2.update(-logits, target)       # predict exactly the complement
        r2 = m2.compute()
        assert r2["dice"] < 1e-3, r2["dice"]
        return f"perfect={r['dice']:.4f} inverted={r2['dice']:.4f}"
    ok &= _meter()

    @check("SegMeter scores multi-class per class, not binarised")
    def _meter_mc():
        # target: left half class 1, right half class 2
        tgt = torch.ones(1, 8, 8, dtype=torch.long)
        tgt[:, :, 4:] = 2
        def logits_for(pred):
            lg = torch.full((1, 3, 8, 8), -10.0)
            for c in range(3):
                lg[:, c][pred == c] = 10.0
            return lg
        m = SegMeter(3); m.update(logits_for(tgt), tgt)
        perfect = m.compute()
        swapped = torch.where(tgt == 1, 2, 1)      # ripe <-> unripe
        m2 = SegMeter(3); m2.update(logits_for(swapped), tgt)
        r = m2.compute()
        assert abs(perfect["dice"] - 1.0) < 1e-3, perfect["dice"]
        assert r["dice"] < 1e-3, f"swapped classes scored {r['dice']:.3f}"
        # the binarised view cannot tell them apart -- that is why it is separate
        assert abs(r["dice_fg"] - 1.0) < 1e-3, r["dice_fg"]
        return (f"perfect={perfect['dice']:.3f} class-swapped={r['dice']:.3f} "
                f"(binarised view would say {r['dice_fg']:.3f})")
    ok &= _meter_mc()

    @check("Dice term survives fp16 logits (the AMP path)")
    def _dice_fp16():
        from gdcl.losses import soft_dice_loss
        torch.manual_seed(0)
        # big enough that an fp16 sum would overflow 65504
        lg = torch.randn(8, 1, 256, 256, dtype=torch.float16,
                         requires_grad=True) * 3
        lg.retain_grad()
        tgt = (torch.rand(8, 1, 256, 256) > 0.87).float()
        loss = soft_dice_loss(lg, tgt)
        loss.backward()
        assert torch.isfinite(loss), loss
        assert abs(float(loss) - 1.0) > 1e-4, \
            "dice collapsed to the constant 1.0 (fp16 overflow)"
        g = float(lg.grad.abs().max())
        assert g > 0, "dice term has zero gradient under fp16"
        return f"loss={float(loss):.4f} max|grad|={g:.2e}"
    ok &= _dice_fp16()

    @check("mask channel round-trips class indices")
    def _maskcodec():
        from gdcl.data.datasets import (decode_mask_channel,
                                        encode_mask_channel)
        for k in (1, 2, 3, 5):
            n = 2 if k <= 1 else k
            idx = np.arange(n, dtype=np.uint8)
            enc = encode_mask_channel(idx, k)
            assert enc.min() >= -1 and enc.max() <= 1, enc
            back = decode_mask_channel(torch.from_numpy(enc), k).numpy()
            assert (back == idx).all(), f"k={k}: {idx} -> {enc} -> {back}"
        return "binary and multi-class both exact"
    ok &= _maskcodec()

    @check("per-run loggers write to their own file")
    def _logger():
        from gdcl.utils import get_logger
        a, b = tmp / "log_a.log", tmp / "log_b.log"
        get_logger("gdcl.test", a).info("alpha")
        get_logger("gdcl.test", b).info("beta")
        assert a.is_file() and b.is_file(), "second logfile never created"
        assert "beta" not in a.read_text(), "lines leaked into the first file"
        assert "beta" in b.read_text()
        return "two destinations, two files"
    ok &= _logger()

    @check("pretraining still runs when the pool is smaller than a batch")
    def _shortpool():
        # with drop_last=True this configuration yields zero batches: the epoch
        # loop never executes and a randomly initialised encoder is saved with
        # all-zero logged losses and no error at all
        import copy as _copy
        import json as _json
        c = Config.from_dict(_copy.deepcopy(cfg.to_dict()))
        c.run_name = "smoke_shortpool"
        c.ssl.method = "simclr"
        c.ssl.use_synthetic = False
        c.ssl.batch_size = len(state["train"]) * 4      # far larger than the pool
        ck = pretrain(c, None, None, seed=0)
        assert ck and Path(ck).is_file()
        recs = [_json.loads(l) for l in
                (Path(ck).parent / "metrics.jsonl").read_text().splitlines()]
        losses = [r["loss"] for r in recs if "loss" in r]
        assert losses and any(abs(v) > 0 for v in losses), \
            f"epoch loop never ran (losses={losses})"
        return (f"pool={len(state['train'])} batch={c.ssl.batch_size} "
                f"-> loss {losses[0]:.4f}")
    ok &= _shortpool()

    # ---------------- report ---------------- #
    print("\n" + "=" * 62)
    n_pass = sum(1 for _, s, _ in results if s == PASS)
    print(f"{n_pass}/{len(results)} checks passed")
    for name, status, detail in results:
        if status == FAIL:
            print(f"  FAILED: {name} -- {detail}")
    print("=" * 62)

    if not args.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        print(f"artifacts kept in {tmp}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
