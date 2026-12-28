# Bone age from hand X-rays

Doctors estimate how mature a child's skeleton is by comparing an X-ray of the left hand with reference images. This
project trains a neural network to make the same estimate, in months, from the X-ray and the child's sex.

> **This is a learning project, not a medical device.** Do not use it to make decisions about anyone's health.

**Status:** in progress. The data checks, image preparation, training code and model experiments are done. The final
model, the final test, the external test and a demo come next. [PLAN.md](PLAN.md) lists every step.

## Results so far

Errors are the average gap between the predicted and the true bone age, on 1,262 images held back from training.

| Method | Average error |
| --- | --- |
| Baseline: always guess the average age for the child's sex | 32.5 months |
| ResNet-50 on 384-pixel images | 6.6 months |
| EfficientNet-B3 on 384-pixel images | 6.6 months |
| ConvNeXt-Tiny on 384-pixel images | 6.4 months |
| ConvNeXt-Tiny on 512-pixel images | **6.2 months** |
| ConvNeXt-Tiny on 256-pixel images | 6.5 months |
| ConvNeXt-Tiny on 384-pixel images, without the child's sex | 7.6 months |
| ConvNeXt-Tiny on 384-pixel images, with boosted contrast | 6.4 months |

- **Larger images help.** 512 pixels beats 384 by 0.18 months (95% range 0.02 to 0.35).
- **The child's sex matters.** Leaving it out adds 1.23 months of error (95% range 0.95 to 1.50).
- **Boosting contrast made no measurable difference,** even on the faintest X-rays.
- **Luck in training is small.** The 512-pixel setup was trained three times from different random starts and gave 6.19,
  6.22 and 6.25 months. The other setups were trained once, so small gaps between them could still be luck.
- **Averaging helps a little.** Predicting five slightly moved copies of each image with one model and averaging them
  gives 6.11 months. Averaging all three models as well gives 6.07, too close to 6.11 to call it better.

The goal is an average error under 6 months on the official test set, which has not been scored yet. Every run is recorded
in [results/runs.csv](results/runs.csv).

## How it works

1. Each X-ray is padded to a square, so the hand is never stretched, and resized once to 384 and 512 pixels.
2. A network pretrained on everyday photos (ResNet, ConvNeXt or EfficientNet) turns the image into features.
3. The child's sex is added as a second input, because girls' bones mature earlier than boys'.
4. A small final network combines both and predicts the bone age.

## How it is tested

- **Tuning:** 12,611 labelled X-rays are split into 11,349 for training and 1,262 for comparing models. The split is
  balanced by sex and age and saved in [splits/](splits/).
- **Final test:** the official RSNA validation set of 1,425 X-rays is scored once, at the very end. No model choice uses
  its labels.
- **External test:** the Digital Hand Atlas, a separate collection, will show how the error varies between ethnic groups.

![Number of training X-rays by bone age, for girls and boys](results/figures/age_by_sex.png)

Very young children and older teenagers are rare in the data, so expect larger errors at both ends of the age range.

## Run it yourself

You need Python 3.11 or newer, about 25 GB of free disk space and, for training, an NVIDIA graphics card. A 4 GB card is
enough.

```
python -m venv .venv
.venv\Scripts\activate          # on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest
```

On Windows, plain `pip` installs PyTorch without graphics card support. To train there, run this before the
`requirements.txt` line:

```
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
```

Next, download the X-rays as described in [docs/data.md](docs/data.md). They are not in this repository. Then:

```
python -m boneage.preprocess                             # resize the training images once
python -m boneage.baseline                               # score the baseline
python -m boneage.train --config configs/run2.yaml       # train one model
python -m boneage.report run2                            # errors by sex and age, learning curve
```

An interrupted training run continues from its last finished epoch when you start it again.

## Data and credits

The X-rays come from the [RSNA Pediatric Bone Age Challenge 2017](https://www.rsna.org/rsnai/ai-image-challenge/RSNA-Pediatric-Bone-Age-Challenge-2017),
through a [copy on Kaggle](https://www.kaggle.com/datasets/kmader/rsna-bone-age). RSNA allows academic, educational and
other non-commercial use. No X-rays or trained weights are published here.

> Halabi SS, Prevedello LM, Kalpathy-Cramer J, et al. The RSNA Pediatric Bone Age Machine Learning Challenge. *Radiology*
> 2019; 290(2):498-503. [doi:10.1148/radiol.2018180736](https://doi.org/10.1148/radiol.2018180736)
