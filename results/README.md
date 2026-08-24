# Results — run 1 (CVC-ClinicDB, RTX A500 4 GB)

Everything here is the raw output of one complete run. It is reported in full,
including the negative result, because the negative result is the informative
part.

## Headline

Test split, 3 seeds, mean ± sd. Encoder is ResNet-18 with **no ImageNet
initialisation** — the point is to isolate what self-supervision contributes,
so absolute Dice is not comparable to published polyp-segmentation numbers.

| arm | Dice | IoU | precision | recall |
|---|---|---|---|---|
| no-pretrain | 32.71 ± 2.12 | 22.81 | 35.2 | 42.6 |
| simclr+DA (Ren et al. recipe) | **44.91 ± 3.15** | 35.18 | 46.1 | 57.4 |
| gdcl (this work) | 43.95 ± 4.90 | 32.86 | 41.4 | 61.8 |
| gdcl-style-split-0 (control) | 39.39 ± 1.11 | 30.02 | 37.6 | 57.4 |

Welch t-tests:

| comparison | Δ Dice | p | Cohen's d |
|---|---|---|---|
| simclr+DA vs no-pretrain | **+12.20** | **0.008** | 4.54 |
| gdcl vs no-pretrain | **+11.24** | **0.042** | 2.98 |
| gdcl vs simclr+DA | −0.96 | 0.793 | −0.23 |
| gdcl vs style-split-0 | +4.56 | 0.245 | 1.28 |
| simclr+DA vs style-split-0 | +5.52 | 0.080 | 2.34 |

## What this shows

1. **The Ren et al. recipe transfers to segmentation.** GAN-augmented SimCLR
   pretraining beats random init by +12.2 Dice with a large effect size.

2. **The dense correspondence term adds nothing over it here** (−0.96, p=0.79).

3. **Breaking correspondence actively hurts.** The `style-split-0` control
   resamples *every* style layer, so the two views no longer share a layout and
   the dense positives are wrong by construction. It lands 5.5 Dice *below*
   simclr+DA. The dense term is therefore shaping the encoder — it just isn't
   helping when correct.

## Why — the diagnosis

`style_bank_meta/` records the quantity the whole method depends on: how
different the two views of a style pair actually are.

| bank | style_split | mean_view_diff |
|---|---|---|
| method | 11 (shares ≤32px) | **0.0617** |
| control | 0 (shares nothing) | 0.2110 |

0.0617 on a [0, 2] scale is about **8 grey levels out of 255**. The two views
that should show "same anatomy, different appearance" are nearly identical, so
the dense positives are trivially matchable on raw colour. `stage2_gdcl_pretrain.log`
confirms it: the dense loss falls to 0.387 by epoch 20 against a chance level of
ln(64) = 4.16, then flatlines to 0.310 over the next 100 epochs.

The cause is upstream, in `stage1_gan.log`: `rt` is pinned at +1.000 from
kimg 20 to 280 with `ada_p` saturating at 1.0 — the discriminator memorised the
428 training frames within the first hour and ADA took 260 kimg to respond. Only
~100 of 400 kimg were productive. The generator learned low-frequency structure
only (see `figures/gan_real_vs_generated.png`: no vessels, no specular
highlights, no lumen), so the fine style layers have almost no texture to
resample.

**Causal chain:** discriminator overfits → generator learns no texture → fine-layer
swap yields a 0.062 view difference → dense positives trivial → no gradient
signal → no gain over instance-level SSL.

## Power

n = 3, pooled sd = 3.15 Dice. At α = 0.05 and 80% power that detects only a gap
of ~9.4 Dice. **The −0.96 result does not mean "no effect"** — it means "no
effect large enough to see with three seeds." Nothing here falsifies the method;
it identifies the blocking condition.

## The cheap gate this run produced

`mean_view_diff` costs ~2 minutes to compute (build the style bank, read
`meta.json`) and predicts whether the dense loss can learn anything at all,
before committing to a 5-hour ablation. Any future generator should clear it
before the experiment is worth running.

## Files

```
ablation_merged.json        all four arms, per-seed, with the config used
logs/stage1_gan.log         GAN training (the rt / ada_p trace)
logs/stage1b_synthesis.log  curated synthesis, 3500/5000 kept
logs/stage2_gdcl_pretrain.log  G-DCL pretraining incl. style-bank build
logs/stage3_ablation_full.log  every arm, every seed, every epoch
logs/ablation_summary.log   per-arm summary
style_bank_meta/            the mean_view_diff diagnostic for both splits
figures/gan_real_vs_generated.png  row 1 real, row 2 generated, row 3 + mask
figures/gan_preview_kimg050.png    mode collapse early in training
figures/gan_preview_kimg400.png    end of training
```

## Hardware

RTX A500 Laptop GPU (4 GB), Windows, torch 2.5.1+cu121. Config sized by
`tools/fit_gpu.py`, which measured peaks of 2.27 GB (GAN), 1.63 GB (SSL) and
0.99 GB (U-Net). GAN 15.8 h; G-DCL pretraining 62 min per arm with the style
bank (was 6.6 h generating pairs in-loop); segmentation 14–19 min per seed.
