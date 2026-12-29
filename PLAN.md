# Bone Age Project: Plan for Claude Code

Work through the phases in order. Start each phase in plan mode, show the plan, and wait for approval before
writing code. A phase is finished only when every "Done when" line is true. Rules and layout are in `CLAUDE.md`.

## How to start

Put `CLAUDE.md` and `PLAN.md` in an empty folder, open Claude Code there, and paste:

```
Read CLAUDE.md and PLAN.md. We are starting Phase 0. Enter plan mode, list exactly what you will
create and which commands you will run, and wait for my approval.
```

At the start of each later phase, paste: `Phase N. Read PLAN.md, plan it, wait for approval.`

## Targets

| Measure | Target |
| --- | --- |
| MAE on the official RSNA validation set (1,425 images) | under 6.0 months, stretch under 5.0 |
| Beats the mean-per-sex baseline | by a wide margin, both reported side by side |
| External test | MAE per ethnic group and sex on the Digital Hand Atlas |
| GPU budget | runs 1 to 5 plus two ablations within about 2 weeks of Kaggle quota |

---

## Phase 0: Setup

- [x] `git init`, `.gitignore` covering `data/`, `cache/`, `outputs/`, `checkpoints/`, `*.pt`, `*.png` outside
      `results/figures/`, `*.dcm`, `.env`, `kaggle.json`
- [x] Create the package layout from `CLAUDE.md` with empty modules and `pyproject.toml` (ruff, pytest settings)
- [x] Virtual environment, install the stack, pin versions in `requirements.txt`
- [x] Check `kaggle --version` and that `kaggle datasets files kmader/rsna-bone-age` works. Flags differ between CLI
      versions, so check `kaggle datasets download --help` before using the commands below. If auth fails, tell
      the user to create an API token; never ask them to paste it in chat
- [x] Data, local: download `boneage-training-dataset.csv` with
      `kaggle datasets download kmader/rsna-bone-age -f boneage-training-dataset.csv -p data/rsna_train`.
      Ask the user whether to download all images (about 10 GB) or work with synthetic test images locally
- [x] Tell the user to download the RSNA validation zip (1.1 GB) from the RSNA challenge page, unzip it into
      `data/rsna_val/`, and upload it to Kaggle as a private dataset. Write the exact steps in `docs/data.md`

Done when: `pytest` runs (even with zero tests), `ruff check .` is clean, the training CSV is in place, and
`docs/data.md` explains every data source, its licence terms and its local and Kaggle paths.

## Phase 1: Data checks and the internal split

- [x] `notebooks/01_explore.ipynb`: bone age histograms by sex, image size distribution, 12 sample images,
      a look for burnt-in text markers and inverted or odd images
- [x] Inspect the RSNA validation files: report the CSV name, column names, row count and how ids map to image
      files. Do not compute anything on its labels
- [x] `boneage.data --make-split`: 90/10 split of the training CSV, stratified by sex and 12-month bone age bins,
      seed 42, saved to `splits/train_val_split.csv` (ids and fold only)
- [x] `BoneAgeDataset` returning `(image, male, target)` where target is the standardised bone age; mean and std
      come from the internal training fold only and are saved to `results/target_stats.json`
- [x] Tests with synthetic images: dataset length, tensor shapes, target round-trip back to months

Done when: the split file is committed, the notebook runs top to bottom, and tests pass.

## Phase 2: Preprocessing cache

- [x] `boneage.preprocess`: read grayscale, pad to a square with zeros, resize with `INTER_AREA` to 384 and 512,
      write uint8 PNGs to `cache/<size>/<source>/<id>.png`, where source is `rsna_train` or `rsna_val`. Optional
      CLAHE flag, off by default
- [x] Unit test: a non-square synthetic image comes out square with its aspect ratio kept
- [x] `kaggle/prep/`: a CPU kernel that builds both caches from `kmader/rsna-bone-age` and the private validation
      dataset into `/kaggle/working`. Ask before pushing it
- [x] Training kernels attach the prep kernel's output through `kernel_sources`, so the cache is built once. Set in
      `kaggle/train/kernel-metadata.json`; run 1 in Phase 4 will be its first real test

Done when: the prep kernel has finished, its output has 12,611 training files and 1,425 validation files per size,
and a contact sheet of 16 cached images looks correct.

## Phase 3: Model, training loop and baseline

- [x] `boneage.baseline`: predict the internal-train mean bone age for each sex; report MAE on the internal
      validation fold and write it to `results/runs.csv` as run 0
- [x] `BoneAgeNet`:

  ```python
  class BoneAgeNet(nn.Module):
      def __init__(self, backbone: str, pretrained: bool = True, sex_dim: int = 32, hidden: int = 256):
          super().__init__()
          self.backbone = timm.create_model(backbone, pretrained=pretrained, in_chans=1, num_classes=0)
          self.sex = nn.Sequential(nn.Linear(1, sex_dim), nn.ReLU())
          self.head = nn.Sequential(
              nn.Linear(self.backbone.num_features + sex_dim, hidden),
              nn.ReLU(),
              nn.Dropout(0.2),
              nn.Linear(hidden, 1),
          )

      def forward(self, image: torch.Tensor, male: torch.Tensor) -> torch.Tensor:
          features = torch.cat([self.backbone(image), self.sex(male)], dim=1)
          return self.head(features).squeeze(1)
  ```

  A config flag `use_sex: false` drops the sex branch for the ablation.
- [x] Transforms: train = shift-scale-rotate (rotation up to 15 degrees), brightness and contrast, normalise;
      eval = normalise only. No vertical flips. Horizontal flip off by default, available as a config flag
- [x] `boneage.train`: AdamW, cosine schedule with 1 warm-up epoch, L1 loss on the standardised target, AMP,
      gradient clipping at 1.0, MAE in months on the internal fold every epoch, `last.pt` every epoch, `best.pt` on
      improvement, resume from `last.pt`, one row per epoch in `outputs/<run>/history.csv`
- [x] CPU smoke test: 2 epochs on 64 synthetic images with `resnet18` and `pretrained: false`, loss decreases
- [x] Configs `run1.yaml` to `run5.yaml` and `ablation_nosex.yaml`, `ablation_size256.yaml`. Runs 4, 5 and the
      ablations use `convnext_tiny` until run 3 picks the backbone. `ablation_clahe.yaml` is an optional extra run

Done when: the smoke test passes on CPU, and a resume after a forced stop continues from the right epoch.

## Phase 4: Experiments on Kaggle

Run one at a time. Before each push, state the config, the expected GPU hours and the quota left.

On 27 December 2026 Kaggle's GPU queue was longer than an hour, so runs are shared between Kaggle and the laptop (RTX
3050, 4 GB). `chunk_size` in each config splits a batch of 32 into pieces that fit.

| Run | Backbone | Size | Data | Question |
| --- | --- | --- | --- | --- |
| 1 | resnet50 | 256 | 2,000 training images | Does the pipeline learn at all? Also time one epoch |
| 2 | resnet50 | 384 | full internal train | First real number |
| 3 | convnext_tiny and efficientnet_b3, one run each | 384 | full | Which backbone? |
| 4 | best of run 3 | 512 | full | Does resolution help? |
| ablation | best of run 3, no sex branch | 384 | full | How much does sex add? |
| ablation | best of run 3 | 256 | full | Completes the size curve |

- [x] After each run: download outputs, append to `results/runs.csv` (run, backbone, size, epochs, best internal
      MAE, GPU minutes, git commit), plot the learning curve to `results/figures/`
- [x] If a run is worse than expected, look at the learning curve and the worst cases before proposing a fix

Done when: every row above is in `results/runs.csv`, and the user has picked the final setup.

Chosen on 28 December 2026: run 4's setup (`convnext_tiny`, 512 pixels, with sex, no contrast boost). The final model,
locked on 29 December before the official set was scored, is run 4 averaged over five views of each image.

## Phase 5: Final model and evaluation

- [x] Run 5: the chosen setup with 2 or 3 seeds; ensemble by averaging; test-time augmentation over the original
      plus 4 light shift and scale copies
- [x] `boneage.evaluate --final`, run once on the official validation set, writes `results/final_metrics.json`:
      overall MAE, MAE by sex, MAE by age band (0-5, 5-10, 10-15, 15+ years), and the baseline's MAE on the same set.
      Scored at 03:23 IST on 29 December 2026 from commit 28fe2ce: 6.14 months (95% range 5.85 to 6.43), baseline
      32.72. This misses the target of under 6.0. Do not score it again or change the model because of it
- [x] Figures: predicted vs true scatter, bias plot (error against true age, with a smoothed trend line), MAE by
      age band bar chart
- [x] `boneage.gradcam`: heatmaps for 12 good and 12 worst cases on the internal fold, plus a check of how much
      heat falls outside the hand. Saved figures are for the README only if the data licence allows it
- [ ] `boneage.external`: inspect the Digital Hand Atlas files first and report their format, label units
      (years or months) and fields to the user before writing the loader. Truth = mean of the two readings, in
      months. Report MAE per ethnic group and sex, with counts

Done when: `final_metrics.json` exists, the official set was scored exactly once (log the timestamp), and the
external table is in `results/external_metrics.csv`.

## Phase 6: Demo

- [x] `app/app.py`: Gradio interface, image upload plus a sex radio button, outputs the predicted bone age in years
      and months and a Grad-CAM overlay. Use the same preprocessing as training. A visible "not for clinical use"
      line
- [ ] Load weights from a Hugging Face model repo; mark the predict function with `@spaces.GPU` for ZeroGPU.
      Waiting: free hosting needs an account older than 30 days with a verified email (checked on 29 December 2026)
- [ ] Run it locally first. Ask before creating the model repo, uploading weights, or creating the Space
- [x] If the user cannot host it, record a short screen capture of the local app for the README instead

Done when: the demo works locally, and on Hugging Face if the user approved it.

## Phase 7: Write-up

- [x] `README.md`: the question, data with attribution, method diagram, results table with the baseline, ablations,
      bias plot, Grad-CAM findings, limits, how to reproduce, licence notes
- [ ] External test in `README.md` and `MODEL_CARD.md`. Waiting for the Digital Hand Atlas test in Phase 5, which needs
      the USC lab's permission first
- [x] `MODEL_CARD.md`: intended use, training data, metrics, known weaknesses (age bands, groups), not for clinical use
- [x] `docs/reproduce.md`: the command behind every number. Rehearsed on 29 December 2026 from a fresh clone, with the
      saved weights of the full runs and made-up data in place of the official set
- [x] Three resume bullets with the real numbers, for the user to edit. Given in the chat, not kept here

Done when: a fresh clone plus `docs/data.md` is enough for someone to reproduce every number in the README.
