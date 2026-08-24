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

## 1. What the paper does

1. Train StyleGAN on unlabelled skin-lesion images.
2. Add 20 000 generated images to the unlabelled pool.
3. Pretrain a ResNet-18 with SimCLR or BYOL on that pool.
4. Freeze the encoder, attach one fully connected layer, classify.

Reported gains: +11.17 % on BCN20000, +3.07 % on HAM10000.

## 2. Why it does not port cleanly to segmentation

**The generated data carries no labels.** Synthetic samples can only ever
improve the encoder. A segmentation decoder still sees the same handful of real
masks.

**Instance-level SSL is trained to discard exactly what segmentation needs.**
SimCLR and BYOL pull together two crops of the same image, which teaches the
encoder to be *invariant* to spatial layout. A segmentation head needs features
that vary with position. Pretraining objective and downstream task pull in
opposite directions.

**Blind sampling is riskier here.** A malformed synthetic image is merely noise
in an unlabelled pool; a malformed synthetic *mask* would be wrong supervision.

## 3. What this project adds

### 3.1 Joint image–mask synthesis

The GAN is trained on 4-channel tensors — RGB plus the mask — so it learns
p(image, mask) rather than p(image). Every draw arrives with a pseudo-mask that
is spatially consistent with its own pixels by construction, and the
discriminator additionally has to judge whether a lesion's appearance and its
outline agree.

`gdcl/models/stylegan.py`, `gdcl/data/datasets.py::GANImageDataset`

### 3.2 Style-layer-perturbed dense positives — the contribution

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

### 3.3 Curated synthesis

Each candidate must pass mask plausibility (area within the range spanned by the
real masks; at most `max_components` connected components, each above a minimum
size), then a discriminator-realism percentile. Thresholds are inferred from the
real masks rather than hand-set.

`gdcl/engine/synthesize.py`

### 3.4 Synthetic mask supervision

Because the masks are generated, `seg.synthetic_supervision` can mix synthetic
(image, pseudo-mask) pairs directly into the labelled batches — an option the
original method has no way to offer.

---

## 4. Pipeline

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

## 5. Layout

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

## 6. Running it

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

## 7. What gets reported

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

## 8. Verification status

`smoke_test.py` runs every stage on real data at toy scale — 29/29 checks pass
on both datasets. Beyond shape and gradient plumbing it asserts the properties
the method depends on:

* sharing **all** style vectors with shared noise reproduces the view exactly
  (`max|a−b| = 0`), which proves the fine-layer swap is the only source of
  difference between the two views;
* a fine-only swap perturbs appearance strictly less than resampling every
  layer;
* `resolve_style_split` never shares every layer (which would collapse the
  dense loss to a no-op);
* the dense loss is far lower on corresponding features than on random ones
  (0.29 vs 4.11 at P=16);
* boundary-biased sampling really concentrates on the mask edge;
* curation rejects empty, saturated and speckled masks and keeps solid blobs;
* the G-DCL encoder's weights differ from the SimCLR encoder's, i.e. the dense
  term actually moves the trunk;
* `SegMeter` returns exactly 1.0 on a perfect prediction and ~0 on its inverse;
* `label_fraction` reduces the training set by the exact expected count;
* the Dice term keeps a non-zero gradient with fp16 logits (the AMP path);
* multi-class scoring is genuinely per class — a prediction that swaps ripe and
  unripe scores 0.00, not 1.00;
* the mask channel round-trips class indices exactly for 2 and K levels;
* per-run loggers write to their own files.

**This is plumbing verification, not an accuracy claim.** No number in this
repo is a result yet — the smoke test trains for two epochs on two dozen
images. The tables have to be produced on a GPU.

An adversarial review pass over the whole codebase found and fixed six real
bugs, four of which were silent rather than crashing. They are recorded here
because each is a trap worth not falling back into:

| bug | how it failed silently |
|---|---|
| `soft_dice_loss` under AMP | fp16 `sigmoid` output summed over 8×256×256 elements overflows fp16's 65504 ceiling → denominator `inf` → the Dice term returned a constant 1.0 with **zero gradient**. Every GPU run would have trained on BCE alone. Fixed by forcing fp32 inside the loss. |
| multi-class `SegMeter` | collapsed every class to foreground before scoring, so a model that swapped ripe and unripe scored a perfect 1.0. Now scored per class, with the binarised number kept separately as `dice_fg`. |
| shipped `style_split: 4` | overrode `style_split_res`, sharing styles only up to 8×8 and resampling every block from 16×16 up — the two views no longer shared a layout, quietly turning the method into its own negative control. Configs now ship `style_split: null`. |
| binarised GAN mask channel | with `num_classes: 3` the synthetic supervision labelled every generated berry "ripe". The channel now encodes class indices as evenly spaced levels. |
| `get_logger` cached by name | every arm and seed after the first got no `train.log`, and its lines landed in the first run's file. Now keyed by name **and** destination. |
| `drop_last=True` in pretraining | a pool smaller than one batch yielded zero batches: the epoch loop never ran and a randomly initialised encoder was saved with all-zero losses and no error. Now adaptive, with a hard failure and a low-batch-count warning. |

---

## 9. Compute, and what to expect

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

### Running on a 4 GB card

4 GB works, but not with the default configs. Parameters are not the problem
(85–310 MB depending on width); the peak is activation memory, and the sharpest
spike is the **R1 gradient penalty**, which needs a double backward through the
discriminator. Start here:

```bash
# 1. measure what actually fits, on your card, with real training steps
python tools/fit_gpu.py --config configs/polyp.yaml --out configs/polyp_mine.yaml

# 2. run the pipeline against the config it wrote
python -m gdcl.engine.train_gan --config configs/polyp_mine.yaml
```

`tools/fit_gpu.py` walks a ladder of settings per stage, runs a genuine
train step at each (D step, R1 double-backward, G step for the GAN; both global
and dense branches for SSL; an AMP step for the U-Net), records
`max_memory_allocated`, and writes the largest configuration that fits inside
85 % of *free* VRAM. Use `--headroom 0.7` if you OOM part-way through a long
run — fragmentation grows over time. `--self-test` exercises the probe itself
on CPU.

`configs/polyp_4gb.yaml` and `configs/strawberry_4gb.yaml` are hand-tuned
starting points if you would rather skip the probe:

| | default | 4 GB |
|---|---|---|
| `gan.channel_max` | 256 | 128 |
| `gan.channel_base` | 16384 | 8192 |
| `gan.batch_size` | 16 | 8 |
| `gan.total_kimg` | 800 | 400 |
| `ssl.batch_size` | 128 | 64 |
| `ssl.epochs` | 200 | 120 |
| `seg.batch_size` | 8 | 4 |
| `seg.seeds` | 5 seeds | 3 seeds |

GAN resolution deliberately stays at 128. Dropping to 64 would leave the style
split only one fine block to resample, which weakens the appearance variation
the dense loss depends on — that is the one parameter not worth trading away.

Three practical notes:

* **Free VRAM, not total.** A Windows desktop with a browser open can hold
  0.5–1 GB before Python starts, so a "4 GB" card often offers ~3 GB. Close
  what you can, or run under WSL2 with the display on integrated graphics.
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` also helps with
  fragmentation on long runs.
* **On native Windows set `num_workers: 0`.** Windows dataloader workers spawn
  slowly and need a `__main__` guard; WSL2 handles the default fine.
* **Consider running Stage 1 on Colab.** The GAN is by far the heaviest stage
  and the only one that needs to run once. A free T4 has 16 GB, so it can train
  the full-width 128 px generator in a few hours; copy `gan.pt` down and run
  Stages 2–3 locally, where 4 GB is comfortable. `notebooks/GDCL_Colab.ipynb`
  does exactly this.

### Letting Claude watch the run

Claude runs in a cloud container and reaches your machine only through a
sandboxed VM with no GPU, so it cannot execute the training itself. It *can*
read any file in a folder you have connected to the session. `tools/run_local.sh`
(WSL/Linux) and `tools/run_local.ps1` (Windows) run the stages in order and
mirror every log — plus the latest GAN previews — into `<connected folder>/runs_logs/`,
so you launch the run and Claude diagnoses it:

```bash
bash tools/run_local.sh                  # WSL2
powershell -ExecutionPolicy Bypass -File tools\run_local.ps1   # Windows
```

Each stage gets its own log with the command, full stderr (so tracebacks and
OOM messages are captured, not just console output), and an exit code. Edit
`CONFIG` / `SHARED` / `STAGES` at the top; set `STAGES="gan"` to run one stage
at a time. `00_env.log` records `nvidia-smi` and the torch CUDA build, which is
the first thing to check when something will not start.

At 4 GB, run the reduced arm set rather than all ten — it still supports the
claim, because it contains the baseline, the paper's method, ours, and the
control that separates them:

```bash
python run_ablation.py --config configs/polyp_4gb.yaml \
    --gan runs/gdcl-polyp-4gb/gan/gan.pt \
    --bank runs/gdcl-polyp-4gb/synth/bank.npz \
    --arms no-pretrain simclr+DA gdcl gdcl-style-split-0
```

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

## 10. Provenance note

The PDF is filed as `2021skinCHASE.pdf`, but it contains no CHASE_DB1
experiments — it evaluates on BCN20000 and HAM10000 only. If a retinal-vessel
comparison was expected, that is a different paper.
