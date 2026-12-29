# Bone age from hand X-rays

Doctors estimate how mature a child's skeleton is by comparing an X-ray of the left hand with reference images. This
project trains a neural network to make the same estimate, in months, from the X-ray and the child's sex.

> **This is a learning project, not a medical device.** Do not use it to make decisions about anyone's health.

**Status:** in progress. The model is final and has been scored on the official test set, and a demo runs on your own
computer. The external test comes next. [PLAN.md](PLAN.md) lists every step.

![The demo: an X-ray is added, the sex is chosen, and the estimated bone age appears with a heatmap](docs/demo.gif)

*The demo with a [public-domain X-ray](https://commons.wikimedia.org/wiki/File:X-ray_of_a_hand_before_automatic_bone_age_calculation.jpg)
by Mikael Häggström (CC0). It shows the hand of a 16-year-old boy, taken because of delayed puberty, so a bone age below his
real age is plausible. It is an example, not a test of the model.*

## Final result

On the 1,425 X-rays of the official test set, the model's estimate is **6.14 months** away from the true bone age on
average (95% range 5.85 to 6.43). Always guessing the average age for the child's sex gives 32.72 months. The goal was
under 6 months, so the model **just misses it**. The set was scored once, on 29 December 2026, and nothing was changed
afterwards.

| Group | X-rays | Average error | Leans |
| --- | --- | --- | --- |
| All | 1,425 | **6.14 months** | 0.1 too old |
| Girls | 652 | 6.53 months | 0.7 too young |
| Boys | 773 | 5.81 months | 0.7 too old |
| 0-5 years | 94 | 7.19 months | 5.1 too old |
| 5-10 years | 394 | 6.86 months | 1.4 too old |
| 10-15 years | 809 | 5.82 months | 0.8 too young |
| 15 years and over | 128 | 5.15 months | 2.3 too young |

"Leans" is the average of predicted minus true age, in months. The estimate is within 12 months of the true bone age for
87% of the X-rays, and the largest single error is 45 months.

![Predicted against true bone age for the official test set](results/figures/final_scatter.png)

![Error by true bone age, with the average trend](results/figures/final_bias.png)

### Known weaknesses

- **Young children are estimated too old.** Under 5 years, the model says 5.1 months too much on average. Few X-rays in
  the training data are of children this young.
- **It reacts to the letters on the film.** X-rays often carry letters beside the hand, which should not matter at all.
  Erasing them moves the estimate by 0.9 months on average and by up to 7.7. Erasing equally large pieces of empty film
  moves it by 0.03 on average.

Heatmaps suggest that the model otherwise looks at the right places: mostly the wrist, the growth plates and the finger
joints. In 194 random X-rays, 4% of the strong heat fell outside the hand. The letter test and the heatmaps used X-rays
held back from training, not the official test set.

## How the model was chosen

These errors are on 1,262 other X-rays, held back from training to compare models.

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

The final model is therefore one ConvNeXt-Tiny at 512 pixels, averaged over five slightly moved copies of each image.
Every run is recorded in [results/runs.csv](results/runs.csv), and the final score in
[results/final_metrics.json](results/final_metrics.json).

## How it works

1. Each X-ray is padded to a square, so the hand is never stretched, and resized once to 384 and 512 pixels.
2. A network pretrained on everyday photos (ResNet, ConvNeXt or EfficientNet) turns the image into features.
3. The child's sex is added as a second input, because girls' bones mature earlier than boys'.
4. A small final network combines both and predicts the bone age.

## How it is tested

- **Tuning:** 12,611 labelled X-rays are split into 11,349 for training and 1,262 for comparing models. The split is
  balanced by sex and age and saved in [splits/](splits/).
- **Final test:** the official RSNA validation set of 1,425 X-rays was scored once, after the model was final. No model
  choice used its labels.
- **External test:** the Digital Hand Atlas, a separate collection, will show how the error varies between ethnic groups.

![Number of training X-rays by bone age, for girls and boys](results/figures/age_by_sex.png)

Very young children and older teenagers are rare in the data. The final test shows this for the youngest, who have the
largest errors, but not for the oldest, who have the smallest.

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

### Try the demo

The demo is a page on your own computer. You add a hand X-ray, choose the child's sex, and get the estimated bone age with
a heatmap of the areas that moved it most. It needs the final model, which is not published here, so train it first:

```
python -m boneage.train --config configs/run4.yaml       # the final model
python -m app.app                                        # then open the address it prints
```

It also works without a graphics card, at about 2 seconds per X-ray. Uploads stay on your computer. The page warns you
when a picture is in colour or shows no clear hand, but it can't catch every wrong picture. **It is not for clinical use.**

## Data and credits

The X-rays come from the [RSNA Pediatric Bone Age Challenge 2017](https://www.rsna.org/rsnai/ai-image-challenge/RSNA-Pediatric-Bone-Age-Challenge-2017),
through a [copy on Kaggle](https://www.kaggle.com/datasets/kmader/rsna-bone-age). RSNA allows academic, educational and
other non-commercial use. No X-rays from these datasets and no trained weights are published here.

> Halabi SS, Prevedello LM, Kalpathy-Cramer J, et al. The RSNA Pediatric Bone Age Machine Learning Challenge. *Radiology*
> 2019; 290(2):498-503. [doi:10.1148/radiol.2018180736](https://doi.org/10.1148/radiol.2018180736)
