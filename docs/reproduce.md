# Reproduce the numbers

Every number in the [README](../README.md) and the [model card](../MODEL_CARD.md) comes from one of the commands below. Run
them from the repo root with the virtual environment active.

**Expect small differences.** Training again never gives exactly the same model. The same setup trained three times gave
6.19, 6.22 and 6.25 months, so a gap of up to about 0.1 months is normal.

## 1. Prepare

1. Install the project as the README describes.
2. Download the RSNA training set and the RSNA validation set as in [data.md](data.md). The steps about Kaggle uploads and
   the Digital Hand Atlas are not needed.
3. Resize the images:

   ```
   python -m boneage.preprocess
   python -m boneage.preprocess --config configs/prep_val.yaml
   ```

## 2. Train

Each line trains one model. The times are from a Tesla T4 on Kaggle, except the two marked ones, which ran on a laptop with
an RTX 3050 (4 GB). An interrupted run continues from its last finished epoch when you start it again.

| Command | Minutes |
| --- | --- |
| `python -m boneage.train --config configs/run2.yaml` | 81 (laptop) |
| `python -m boneage.train --config configs/run3_efficientnet_b3.yaml` | 100 (laptop) |
| `python -m boneage.train --config configs/run3_convnext_tiny.yaml` | 59 |
| `python -m boneage.train --config configs/run4.yaml` | 109 |
| `python -m boneage.train --config configs/ablation_size256.yaml` | 28 |
| `python -m boneage.train --config configs/ablation_nosex.yaml` | 56 |
| `python -m boneage.train --config configs/ablation_clahe.yaml` | 55 |
| `python -m boneage.train --config configs/run5_seed43.yaml` | 102 |
| `python -m boneage.train --config configs/run5_seed44.yaml` | 102 |

Only `run4` is needed for the final model and the demo. To check your setup first, `configs/run1.yaml` trains a small test
model on 2,000 images in a few minutes. Its error should end at about 11 to 12 months. It gave 11.4 on Kaggle and 11.9 on
the laptop.

## 3. Score

Run these in order, because the later ones read files that the earlier ones save.

| Number | Command | Where to look |
| --- | --- | --- |
| Images for training and for comparing models | `python -m boneage.data --make-split` | Printed. The split file does not change |
| Chart of ages by sex | `jupyter nbconvert --to html --execute notebooks/01_explore.ipynb --output-dir outputs/explore` | `results/figures/age_by_sex.png` |
| Baseline, 32.5 months | `python -m boneage.baseline` | Printed |
| Error of each model | `python -m boneage.report run4`, and the same for the other runs | Printed, with the learning curve in `results/figures/` |
| Averaging five copies and three models | `python -m boneage.evaluate --averages --members run4 run5_seed43 run5_seed44` | Printed |
| Heat outside the hand | `python -m boneage.gradcam --checkpoint checkpoints/run4/best.pt` | `random` in `results/gradcam_summary.json` |
| Effect of the letters | `python -m boneage.markers --checkpoint checkpoints/run4/best.pt` | `results/marker_summary.json` |

## 4. Score your model on the official test set

The repository holds the score of the original model, and `--final` refuses to replace it. That is on purpose: a test set
that is scored again and again stops being a fair test. To score **your own** model, let it write to another place:

1. Copy `configs/final.yaml` to `outputs/my_final.yaml` and change two lines in the copy:

   ```yaml
   output_dir: outputs/my_final
   metrics_json: outputs/my_final/final_metrics.json
   ```

2. Commit your changes on your own computer. The score is stored together with the version of the code, so the command stops
   if there are uncommitted changes.
3. Score the model, then draw the figures and work out the comparisons:

   ```
   python -m boneage.evaluate --final --final-config outputs/my_final.yaml
   python -m boneage.figures outputs/my_final/scored_predictions.csv --figure-dir outputs/my_final
   python -m boneage.summary --final-config outputs/my_final.yaml --output outputs/my_final/summary.json
   ```

| Number | File |
| --- | --- |
| Final error, by sex and age, and the baseline | `outputs/my_final/final_metrics.json`, compare with [results/final_metrics.json](../results/final_metrics.json) |
| Differences between models with their 95% ranges, X-rays within 12 months, largest error | `outputs/my_final/summary.json`, compare with [results/summary.json](../results/summary.json) |
| Scatter, bias and age charts | `outputs/my_final/final_*.png` |

This also works once per model. After that it refuses, just like the original.

## 5. Not reproducible from here

- **The recording of the demo** uses a public X-ray that the README links to. Upload it to the demo to compare.
- **The challenge's best results,** 4.2 to 4.5 months, are quoted from the
  [challenge paper](https://doi.org/10.1148/radiol.2018180736).
