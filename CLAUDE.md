# Bone Age Prediction from Hand X-Rays

A PyTorch model that predicts a child's bone age in months from a left-hand X-ray plus sex.
Trained on the RSNA Pediatric Bone Age dataset, scored once on the official RSNA validation set,
then tested externally on the USC Digital Hand Atlas by ethnic group. The work plan is in `PLAN.md`.

## Hard rules

- Never commit images, datasets, model weights or anything under `data/`, `cache/`, `outputs/` or `checkpoints/`.
- Never read, print or copy `~/.kaggle/kaggle.json` or any Hugging Face token.
- The official RSNA validation set (`data/rsna_val/`) is the final test set. Only `boneage.evaluate --final` may read
  its labels. The resize step (`boneage.preprocess`) may read its images, but never its labels. Tune only on the
  internal split in `splits/train_val_split.csv`.
- Ask before every `kaggle kernels push`, every Hugging Face upload, and every `git push`. Each one uses quota or
  publishes something.
- Run `pytest` and `ruff check .` before saying a task is done.
- This is a learning project, not a medical device. The README, model card and demo must say so.

## Code style

- No inline comments. Clear names, small functions and type hints instead.
- Short docstrings only where a public function's contract is not obvious from its name and types.
- Python 3.12+, formatted and linted with `ruff`.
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
  preprocess.py      pad to square, resize, cache to disk, pack and unpack archives
  transforms.py      albumentations pipelines for train and eval
  model.py           BoneAgeNet: timm backbone + sex branch + head
  train.py           training loop, AMP, checkpoint and resume, CSV logging
  ensemble.py        averages several trained runs and several fixed views of each image
  evaluate.py        metrics, breakdowns, worst cases, run comparisons; --averages to compare ways of averaging on
                     the internal fold; --final to score the official set, once
  figures.py         scatter, bias and age band figures, and the shared chart style
  external.py        Digital Hand Atlas loader and per-group evaluation
  predict.py         one X-ray file in, estimate and heatmap picture out, for the demo
  gradcam.py         heatmap galleries, and how much heat falls outside the hand
  markers.py         how much predictions change when the letter markers beside the hand are erased
  baseline.py        mean-age-per-sex baseline
  runlog.py          adds a finished run's row to results/runs.csv
  report.py          learning curve, breakdown, comparison and worst cases of a finished run
  summary.py         the README's comparisons and error spread, from saved predictions only
configs/             data.yaml, prep*.yaml, machine_*.yaml (folders and workers), run_base.yaml (settings all runs
                     share), and one YAML per run with what differs: run1.yaml ... run4.yaml, run5_seed*.yaml,
                     ablation_*.yaml. final.yaml names the runs and views that make up the final model
kaggle/
  pack.py            bundles the package into the one script a push uploads (bundle.py, not committed)
  prep/              kernel that builds the image cache
  train/             kernel that trains one or more configs
splits/              train_val_split.csv (ids only, safe to commit)
results/             runs.csv, final_metrics.json, gradcam_summary.json, marker_summary.json, summary.json,
                     figures/*.png (no patient images)
MODEL_CARD.md        what the model is and isn't for, results, weaknesses
docs/                data.md (sources and terms), reproduce.md (the command behind every number), demo.gif
app/                 Gradio demo for this computer (app.py, style.css). It loads nothing from the internet
notebooks/           01_explore.ipynb
tests/               pytest, using synthetic images generated in the tests. test_docs.py fails when a number in the
                     README, model card or guide differs from the result files
```

## Data locations

| Data | Local path | Kaggle source |
| --- | --- | --- |
| RSNA training images + CSV | `data/rsna_train/` | `kmader/rsna-bone-age` |
| RSNA official validation | `data/rsna_val/` | private dataset `<user>/rsna-bone-age-validation` |
| Digital Hand Atlas | `data/dha/` | none: it stays on the laptop, see `docs/data.md` |
| Resized image cache | `cache/<size>/rsna_train/` and `rsna_val/` | `rsna_train_<size>.tar` and `rsna_val_<size>.tar` from the `prep` kernel, attached as a kernel source |

Paths come from the config, so the same code runs locally and on Kaggle. Kaggle mounts a dataset at
`/kaggle/input/datasets/<owner>/<name>/` or, in older notebooks, `/kaggle/input/<name>/`; configs list both.

## Commands

```
python -m boneage.data --make-split
python -m boneage.preprocess --size 384 --size 512
python kaggle/pack.py kaggle/prep
python -m boneage.baseline
python -m boneage.train --config configs/run1.yaml
python -m boneage.runlog outputs/run1/summary.json
python -m boneage.report run2 --against run1
python -m boneage.evaluate --checkpoint checkpoints/run4/best.pt
python -m boneage.evaluate --averages --members run4 run5_seed43 run5_seed44
python -m boneage.gradcam --checkpoint checkpoints/run4/best.pt
python -m boneage.markers --checkpoint checkpoints/run4/best.pt
python -m boneage.preprocess --config configs/prep_val.yaml
python -m boneage.evaluate --final
python -m boneage.figures outputs/final/scored_predictions.csv
python -m boneage.summary
python -m boneage.external
python -m app.app
python kaggle/pack.py kaggle/train --config configs/run1.yaml
kaggle kernels push -p kaggle/train
kaggle kernels status <user>/boneage-train
kaggle kernels output <user>/boneage-train -p . --file-pattern "(best\.pt|history|summary|val_predictions)"
kaggle quota
```

## Kaggle workflow

Phase 4 runs on the laptop while Kaggle's GPU queue is long: `python -m boneage.train --config configs/<run>.yaml`.
It resumes from `last.pt` after an interruption. The steps below apply when a run goes to Kaggle.

- GPU: two T4s, about 30 GPU hours a week, 12-hour sessions. Train on one GPU unless a run needs more.
- `kaggle/train/kernel-metadata.json` sets `enable_gpu: true` and lists `dataset_sources` and `kernel_sources`.
  The title must match the slug in `id`.
- `kaggle/pack.py` bundles the package, the split and the chosen configs into the script that is pushed. Commit first,
  so the run records a clean commit. `--config` takes several files, which one job then trains in order.
- Every epoch saves `last.pt` and, when validation MAE improves, `best.pt` to `/kaggle/working/checkpoints/<run>/`.
  Training resumes from `last.pt` if it exists. A new push starts with an empty `/kaggle/working`, so all runs of
  a push have to fit in one session.
- After a run: download outputs into the repo root, which fills `checkpoints/<run>/` and `outputs/<run>/`. Do this
  before the next push. Then append the row to `results/runs.csv` with `boneage.runlog`, run `boneage.report`,
  report the MAE to the user, and propose the next run.
