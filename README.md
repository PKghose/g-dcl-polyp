# G-DCL — Generative Dense Contrastive Learning for label-efficient segmentation

An extension of *"Improve Image-based Skin Cancer Diagnosis with Generative
Self-Supervised Learning"* (Ren, Guo, Yu & Whitney, UC Berkeley, 2021) from
classification to **segmentation**, with a new pretraining signal that the
original recipe cannot produce.

Implemented and validated against two datasets:

| dataset | task | train / valid / test | notes |
|---|---|---|---|
| `polyp` | binary lesion segmentation | 428 / 122 / 62 | CVC-ClinicDB layout, 384×288 RGB frames, `Original/` + `GT/` |
| `Strawberry` | ripe / unripe segmentation | 138 / 22 / 40 | Roboflow YOLO-seg polygons, 1280×720; 7 train images ship without a label file and are handled as background-only |

---

## 0. Results at a glance (run 1, CVC-ClinicDB)

ResNet-18, **no ImageNet init** — the point is to isolate the self-supervised
contribution, so absolute Dice is not comparable to published polyp numbers.
3 seeds, mean ± sd.

| arm | Dice | Δ vs no-pretrain | p |
|---|---|---|---|
| no-pretrain | 32.71 ± 2.12 | — | — |
| simclr+DA (the paper's recipe) | **44.91 ± 3.15** | **+12.20** | **0.008** |
| gdcl (this work) | 43.95 ± 4.90 | +11.24 | 0.042 |
| gdcl-style-split-0 (control) | 39.39 ± 1.11 | +6.68 | 0.052 |

**The paper's claim transfers to segmentation** (+12.2 Dice, d = 4.54).
**The dense term does not beat it here** (−0.96 vs simclr+DA, p = 0.79).

The diagnosis is measured, not guessed: the style bank records
`mean_view_diff = 0.0617` for the method split against `0.2110` for the
control — about 8 grey levels out of 255, so the two "different appearance"
views are nearly identical and the dense positives are trivially matchable.
The dense loss collapses to 0.31 against a chance level of 4.16 within 20
epochs. That traces to a discriminator that memorised the 428 training frames
within the first hour (`rt` pinned at +1.0 for 260 kimg), leaving a generator
with no high-frequency texture for the fine style layers to resample.

Two caveats stated plainly: **n = 3 is underpowered** (detectable gap ~9.4
Dice, so −0.96 means "not measurable here", not "no effect"), and breaking
correspondence deliberately (`style-split-0`) costs 5.5 Dice, so the dense term
*is* shaping the encoder — it is starved of signal, not inert.

Full numbers, logs and figures: [`results/`](results/).

---




## 1. What this project adds

### 1.1 Joint image–mask synthesis

The GAN is trained on 4-channel tensors — RGB plus the mask — so it learns
p(image, mask) rather than p(image). Every draw arrives with a pseudo-mask that
is spatially consistent with its own pixels by construction, and the
discriminator additionally has to judge whether a lesion's appearance and its
outline agree.

`gdcl/models/stylegan.py`, `gdcl/data/datasets.py::GANImageDataset`

### 1.2 Style-layer-perturbed dense positives — the contribution

In StyleGAN's W+ space, coarse style vectors drive the low-resolution blocks
(pose, shape, layout) and fine vectors drive the high-resolution blocks (colour
scheme, micro-texture). Hold the coarse vectors fixed, resample only the fine
ones, and **share the per-layer noise**:

```python
img_a, img_b = G.style_pair(z, style_split=split)   # gdcl/models/stylegan.py
```

The result is two images with the **same spatial layout and different
appearance**. Pixel (i, j) in one depicts the same structure as pixel (i, j) in
the other, so they form a *dense* positive pair, and every other location in
the same image is a negative:

```python
loss = dense_correspondence_loss(d_a, d_b, mask, temperature=0.2,
                                 num_points=64, boundary_ratio=0.5)
```

This is the part a photometric augmentation cannot imitate. Colour jitter
applies one global transform to every pixel, so a network can undo it with a
per-image bias. Resampling the generator's fine layers resamples the *texture
statistics themselves* — specular highlights move, mucosa grain changes, the
illumination gradient is redrawn — while the anatomy stays put.

Three details make the loss behave:

* **Boundary-biased sampling.** Half the correspondences are drawn from the
  lesion boundary (via a morphological gradient of the co-generated mask),
  where features must actually change over a few pixels. This is available only
  because the mask was generated alongside the image.
* **Near-neighbour exclusion.** Adjacent stride-8 locations share most of their
  receptive field, so treating them as negatives is label noise. Correspondences
  within `exclude_radius` of the positive are masked out of the denominator.
* **Region prototypes.** A foreground/background prototype contrast runs
  alongside the point-wise term, giving an object-level signal to complement the
  pixel-level one.

`gdcl/losses.py`, `gdcl/engine/pretrain.py`

### 1.3 Curated synthesis

Each candidate must pass mask plausibility (area within the range spanned by the
real masks; at most `max_components` connected components, each above a minimum
size), then a discriminator-realism percentile. Thresholds are inferred from the
real masks rather than hand-set.

`gdcl/engine/synthesize.py`

### 1.4 Synthetic mask supervision

Because the masks are generated, `seg.synthetic_supervision` can mix synthetic
(image, pseudo-mask) pairs directly into the labelled batches — an option the
original method has no way to offer.

---

## 2. Pipeline

```
                 real (image, mask)
                         │
     ┌───────────────────┴────────────────────┐
     │ Stage 1  joint 4-ch StyleGAN2 + ADA    │
     └───────────────────┬────────────────────┘
                         │
     ┌───────────────────┴────────────────────┐
     │ Stage 1b  sample → curate → bank.npz   │
     └──────┬────────────────────────┬────────┘
            │ images                 │ style pairs (on the fly)
            ▼                        ▼
     ┌──────────────────┐   ┌─────────────────────────────┐
     │ instance SSL     │ + │ dense correspondence loss   │   Stage 2
     │ (SimCLR / BYOL)  │   │ + region prototypes         │
     └──────────┬───────┘   └───────────┬─────────────────┘
                └───────────┬───────────┘
                    ResNet-18 encoder
                            │
     ┌──────────────────────┴───────────────────────┐
     │ Stage 3  U-Net fine-tuning  → Dice / IoU     │
     │          (+ paper's frozen linear probe)     │
     └──────────────────────────────────────────────┘
```

---

## 3. Layout

```
gdcl/
  config.py               dataclass config, YAML load/save, dotted overrides
  losses.py               NT-Xent, BYOL, dense correspondence, region, Dice/BCE
  metrics.py              per-image + dataset Dice/IoU, mean±std summariser
  utils.py                seeding, logging, EMA, checkpoints
  data/
    polyp.py              CVC-ClinicDB style indexing
    strawberry.py         YOLO-seg polygon parsing and rasterisation
    datasets.py           Record abstraction + every torch Dataset
    transforms.py         SimCLR views (paper Fig. 4), joint seg transforms
  models/
    stylegan.py           compact StyleGAN2 + style_pair()
    ada.py                adaptive discriminator augmentation
    encoder.py            ResNet trunk exposing pooled + multi-scale features
    unet.py               U-Net decoder with scSE attention
    ssl_heads.py          SimCLR / BYOL / G-DCL heads
  engine/
    train_gan.py          Stage 1
    synthesize.py         Stage 1b
    pretrain.py           Stage 2
    finetune_seg.py       Stage 3
    linear_probe.py       the paper's frozen-encoder protocol, preserved
configs/
  polyp.yaml, strawberry.yaml          defaults (assume >= 10 GB VRAM)
  polyp_4gb.yaml, strawberry_4gb.yaml  hand-tuned for a 4 GB card
tools/
  fit_gpu.py              measures what fits on your GPU, writes a config
  run_local.sh/.ps1       run the stages, mirror logs where Claude can read them
run_ablation.py           reproduces Tables I–IV
smoke_test.py             29 end-to-end checks at toy scale
notebooks/GDCL_Colab.ipynb
```

---

## 4. Running it

Expected data layout:

```
data/polyp/{train,valid,test}/{Original,GT}/*.png
data/Strawberry/{train,valid,test}/{images,labels}/  + data.yaml
```

```bash
pip install -r requirements.txt

# 0. verify everything end to end (a few minutes on CPU)
python smoke_test.py --root data/polyp --dataset polyp

# 1. joint image+mask GAN
python -m gdcl.engine.train_gan --config configs/polyp.yaml

# 2. sample and curate
python -m gdcl.engine.synthesize --config configs/polyp.yaml \
    --gan runs/gdcl-polyp/gan/gan.pt

# 3. pretraining (method comes from the config; override inline)
python -m gdcl.engine.pretrain --config configs/polyp.yaml \
    --gan runs/gdcl-polyp/gan/gan.pt \
    --bank runs/gdcl-polyp/synth/bank.npz

# 4. segmentation
python -m gdcl.engine.finetune_seg --config configs/polyp.yaml \
    --encoder runs/gdcl-polyp/ssl_gdcl/encoder.pt \
    --bank runs/gdcl-polyp/synth/bank.npz --seed 0

# 5. the full comparison
python run_ablation.py --config configs/polyp.yaml \
    --gan runs/gdcl-polyp/gan/gan.pt \
    --bank runs/gdcl-polyp/synth/bank.npz \
    --label-fractions 0.05 0.1 0.25 0.5 1.0
```

Any config field can be overridden from the command line:

```bash
python -m gdcl.engine.pretrain --config configs/polyp.yaml \
    --set ssl.method=byol ssl.epochs=50 ssl.dense_weight=0.5
```

Switch datasets by swapping the config. For strawberry, `data.num_classes: 3`
gives background / ripe / unripe; set it to `1` for a ripeness-agnostic
foreground mask.

---

## 5. What gets reported

`run_ablation.py` mirrors the paper's table structure, with Dice and IoU in
place of accuracy, as mean ± std over `seg.seeds`:

| table | question | arms |
|---|---|---|
| I | does SSL pretraining help at all? | `no-pretrain`, `simclr`, `byol` |
| II | does GAN augmentation improve the representation? | `± DA` for both methods |
| III | does dense correspondence beat instance-level SSL *on the same generated data*? | `simclr+DA`, `gdcl-dense-only`, `gdcl`, `gdcl+synthsup` |
| III-abl | where does the gain come from? | `gdcl-no-boundary`, `gdcl-style-split-0` |
| IV | does the benefit grow as labels get scarcer? | label-fraction sweep |

**`gdcl-style-split-0` is the control that matters.** With `style_split=0`
every layer is resampled, so the two views no longer share a layout and the
dense "positives" are wrong by construction — while the amount of generated
data, the model, and the schedule are all unchanged. If `gdcl` beats
`style-split-0`, the gain came from *correspondence*, not from *more GAN
images*. Report it.

---



## 6. Compute, and what to expect

Per dataset, roughly:

| stage | T4 (16 GB) | A100 | 4 GB card, reduced config |
|---|---|---|---|
| Stage 1, GAN | 6–10 h (800 kimg) | 2–3 h | 8–15 h (400 kimg, narrower) |
| Stage 1b, curated synthesis | minutes | minutes | ~15 min |
| Stage 2, SSL | 1–2 h (200 ep) | ~40 min | 1.5–3 h (120 ep) |
| Stage 3, U-Net × seeds | 1–2 h (5 seeds) | ~40 min | 1.5–3 h (3 seeds) |

The 4 GB column assumes a GTX 1650 / RTX 3050-class card and is a rough guess —
your first `train_gan` log line reports elapsed minutes per kimg, so extrapolate
from that rather than from this table. Stage 1 dominates and runs **once**;
budget one GAN run plus one (Stage 2 + Stage 3) per ablation arm.

The full grid is 10 arms. On anything under ~8 GB, run the four-arm subset in
the 4 GB section instead — roughly a third of the cost, and it still contains
the baseline, the paper's method, ours, and the control.


### Things worth knowing before you trust a number

* **The GAN is the bottleneck.** With 428 (polyp) or 138 (strawberry) images,
  ADA is doing heavy lifting. Watch `ada_p` in the log: if it pins at 1.0 the
  discriminator is still overfitting and the samples will be poor — shorten the
  run or raise `ada_target`. Check `runs/*/gan/preview_*.png`; the second row
  overlays the generated mask on the generated image, and if those two disagree
  the joint distribution has not been learned and the dense loss will train on
  nonsense.
* **The polyp split is sequential** (frames 1–428 / 429–550 / 551–612), so
  train and test come from different sequences. Good — but it also means the
  test set is small and correlated, and 62 frames will give visible seed
  variance. Report std, not just the mean.
* **Strawberry is severely imbalanced** — foreground is ~0.4 % of pixels.
  Expect Dice near zero for the first epochs. `SegLoss(pos_weight=...)` is
  wired up if you need it, and the Dice term already helps.
* **`style_split_res` is the knob to sweep.** The default (64) shares
  everything up to 32×32 and resamples only the two finest blocks. Sharing less
  gives more appearance diversity but weaker correspondence. It is the natural
  ablation figure for a write-up.


