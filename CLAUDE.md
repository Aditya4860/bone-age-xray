# Bone Age Prediction from Hand X-Rays

A PyTorch model that predicts a child's bone age in months from a left-hand X-ray plus sex.
Trained on the RSNA Pediatric Bone Age dataset, scored once on the official RSNA validation set,
then tested externally on the USC Digital Hand Atlas by ethnic group. The work plan is in `PLAN.md`.

## Hard rules

- Never commit images, datasets, model weights or anything under `data/`, `cache/`, `outputs/` or `checkpoints/`.
- Never read, print or copy `~/.kaggle/kaggle.json` or any Hugging Face token.
- The official RSNA validation set (`data/rsna_val/`) is the final test set. No code may load it except
  `boneage.evaluate` with the `--final` flag. Tune only on the internal split in `splits/train_val_split.csv`.
- Ask before every `kaggle kernels push`, every Hugging Face upload, and every `git push`. Each one uses quota or
  publishes something.
- Run `pytest` and `ruff check .` before saying a task is done.
- This is a learning project, not a medical device. The README, model card and demo must say so.

## Code style

- No inline comments. Clear names, small functions and type hints instead.
- Short docstrings only where a public function's contract is not obvious from its name and types.
- Python 3.11+, formatted and linted with `ruff`.
- One config file per run in `configs/`, loaded into a dataclass. No magic numbers in training code.
- Fixed seeds everywhere (`random`, `numpy`, `torch`), set from the config.

## Stack

`torch`, `torchvision`, `timm`, `albumentations`, `opencv-python-headless`, `numpy`, `pandas`, `scikit-learn`,
`pyyaml`, `matplotlib`, `grad-cam`, `gradio`, `huggingface_hub`, `kaggle`, `pytest`, `ruff`, `ipykernel`,
`nbconvert`.
Pin exact versions in `requirements.txt` once Phase 0 installs them.

## Repo layout

```
boneage/
  config.py          dataclass config + YAML loader
  data.py            CSV loading, split creation, Dataset class
  preprocess.py      pad to square, resize, cache to disk
  transforms.py      albumentations pipelines for train and eval
  model.py           BoneAgeNet: timm backbone + sex branch + head
  train.py           training loop, AMP, checkpoint and resume, CSV logging
  evaluate.py        metrics, breakdowns, bias plot, worst cases; --final for the official set
  external.py        Digital Hand Atlas loader and per-group evaluation
  gradcam.py         heatmap generation and gallery
  baseline.py        mean-age-per-sex baseline
configs/             one YAML per run: run0.yaml ... run5.yaml, ablation_*.yaml
kaggle/
  prep/              kernel that builds the image cache
  train/             kernel that runs one config
splits/              train_val_split.csv (ids only, safe to commit)
results/             runs.csv, final_metrics.json, figures/*.png (no patient images)
app/                 Gradio demo (app.py, requirements.txt)
notebooks/           01_explore.ipynb
tests/               pytest, using synthetic images generated in the tests
```

## Data locations

| Data | Local path | Kaggle source |
| --- | --- | --- |
| RSNA training images + CSV | `data/rsna_train/` | `kmader/rsna-bone-age` |
| RSNA official validation | `data/rsna_val/` | private dataset `<user>/rsna-bone-age-validation` |
| Digital Hand Atlas | `data/dha/` | private dataset `<user>/digital-hand-atlas` |
| Resized image cache | `cache/384/`, `cache/512/` | output of the `prep` kernel, attached as a kernel source |

Paths come from the config, so the same code runs locally and on Kaggle (`/kaggle/input/...`).

## Commands

```
python -m boneage.data --make-split
python -m boneage.preprocess --size 384 --size 512
python -m boneage.baseline
python -m boneage.train --config configs/run1.yaml
python -m boneage.evaluate --checkpoint checkpoints/run4/best.pt
python -m boneage.evaluate --checkpoint checkpoints/run5/best.pt --final
python -m boneage.external --checkpoint checkpoints/run5/best.pt
python -m boneage.gradcam --checkpoint checkpoints/run5/best.pt
kaggle kernels push -p kaggle/train
kaggle kernels status <user>/boneage-train
kaggle kernels output <user>/boneage-train -p outputs/<run>
```

## Kaggle workflow

- GPU: two T4s, about 30 GPU hours a week, 12-hour sessions. Train on one GPU unless a run needs more.
- `kaggle/train/kernel-metadata.json` sets `enable_gpu: true` and lists `dataset_sources` and `kernel_sources`.
  The title must match the slug in `id`.
- The kernel installs the repo from GitHub, or the script is copied in by a small packer, then runs one config.
- Every epoch saves `last.pt` and, when validation MAE improves, `best.pt` to `/kaggle/working`. Training resumes
  from `last.pt` if it exists.
- After a run: download outputs, append the row to `results/runs.csv`, report the MAE to the user, and propose the
  next run.
