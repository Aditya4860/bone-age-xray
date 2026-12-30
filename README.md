# Bone age from hand X-rays

Doctors estimate how mature a child's skeleton is by comparing an X-ray of the left hand with reference images. How close
can a neural network get, given only the X-ray and the child's sex? This project trains one on 11,349 X-rays, and tests it
once on 1,425 X-rays that played no part in building it.

> **This is a learning project, not a medical device.** Do not use it to make decisions about anyone's health.

**[Try the demo online](https://huggingface.co/spaces/Aditya4860/bone-age-xray)** with the example X-ray.
Please don't upload a patient's X-ray.

![The demo: an X-ray is added, the sex is chosen, and the estimated bone age appears with a heatmap](docs/demo.gif)

*The demo with a [public-domain X-ray](https://commons.wikimedia.org/wiki/File:X-ray_of_a_hand_before_automatic_bone_age_calculation.jpg)
by Mikael Häggström (CC0). It shows the hand of a 16-year-old boy, taken because of delayed puberty, so a bone age below his
real age is plausible. It is an example, not a test of the model.*

## Result

On the official test set, the estimate is **6.14 months** away from the true bone age on average (95% range 5.85 to 6.43).
Always guessing the average age for the child's sex gives 32.72 months. The goal was under 6 months, so the model **just
misses it**.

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

Better models exist. The best five results in the
[challenge this data comes from](https://doi.org/10.1148/radiol.2018180736) were 4.2 to 4.5 months. The challenge also had a
separate test set of 200 X-rays, which this project does not use, so the numbers are not directly comparable.

![Predicted against true bone age for the official test set](results/figures/final_scatter.png)

## Limits

- **Young children are estimated too old.** Under 5 years, the model says 5.1 months too much on average. Few X-rays in
  the training data are of children this young.
- **It reacts to the letters on the film.** X-rays often carry letters beside the hand, which should not matter at all.
  Erasing them moves the estimate by 0.9 months on average and by up to 7.7. Erasing equally large pieces of empty film
  moves it by 0.03 on average.
- **Other hospitals are untested.** The training and test X-rays come from the same collection. The model may do worse on
  X-rays from other places or machines.
- **Differences between ethnic groups are unknown,** because the data does not record them. A test on a second collection,
  the Digital Hand Atlas, is planned for this. It has not been done, because it needs its owners' permission first.

![Error by true bone age, with the average trend](results/figures/final_bias.png)

Heatmaps suggest that the model otherwise looks at the right places: mostly the wrist, the growth plates and the finger
joints. In 194 random X-rays, 4% of the strong heat fell outside the hand. The letter test and the heatmaps used X-rays
held back from training, not the official test set. The [model card](MODEL_CARD.md) sums up what the model is and isn't for.

## How it works

```mermaid
flowchart TD
    xray["Hand X-ray"] --> copies["Pad to a square,<br>resize to 512 px,<br>make five moved copies"]
    copies --> network["ConvNeXt-Tiny,<br>pretrained on photos"]
    network --> head["Two small final layers"]
    sex["Child's sex"] --> head
    head --> age["Bone age in months,<br>the average of<br>five estimates"]
```

1. Each X-ray is padded to a square, so the hand is never stretched, and resized to 512 pixels.
2. A network pretrained on everyday photos turns the image into features.
3. The child's sex is added as a second input, because girls' bones mature earlier than boys'.
4. Two small final layers combine both and give the bone age. The model does this for five slightly moved copies of the
   X-ray, and the final estimate is their average.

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
- **Boosting contrast made no measurable difference,** even on the faintest quarter of the X-rays.
- **Luck in training is small.** The 512-pixel setup was trained three times from different random starts and gave 6.19,
  6.22 and 6.25 months. The other setups were trained once, so small gaps between them could still be luck.
- **Averaging helps a little.** Predicting five slightly moved copies of each image with one model and averaging them
  gives 6.11 months. Averaging all three models as well gives 6.07, too close to 6.11 to call it better.

The final model is therefore one ConvNeXt-Tiny at 512 pixels, averaged over five copies of each image.

## How it was tested

- **Tuning:** 12,611 labelled X-rays are split into 11,349 for training and 1,262 for comparing models. The split is
  balanced by sex and age and saved in [splits/](splits/).
- **Final test:** the official RSNA validation set of 1,425 X-rays was scored once, on 29 December 2026, after the model
  was final. No model choice used its labels, and nothing was changed afterwards.

![Number of training X-rays by bone age, for girls and boys](results/figures/age_by_sex.png)

## Run it yourself

You need Python 3.12 or newer, about 25 GB of free disk space and, for training, an NVIDIA graphics card. A 4 GB card is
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

The X-rays are not in this repository. [docs/data.md](docs/data.md) explains how to download them, and
[docs/reproduce.md](docs/reproduce.md) lists the command behind every number on this page.

**The demo** is [online](https://huggingface.co/spaces/Aditya4860/bone-age-xray) and needs no setup. If nobody has used it
for a while, it takes a moment to wake up. You can also run it on your own computer. The trained model is not published,
so train it first:

```
python -m boneage.preprocess                             # resize the training images once
python -m boneage.train --config configs/run4.yaml       # the final model
python -m app.app                                        # then open the address it prints
```

On your own computer, uploads stay there, and it also works without a graphics card, at about 2 seconds per X-ray. Uploads
to the online demo go to Hugging Face. Both versions warn you when a picture is in colour or shows no clear hand, but they
can't catch every wrong picture. [docs/hosting.md](docs/hosting.md) explains how to put your own copy online.

## Data, licences and credits

- **Code:** [MIT licence](LICENSE).
- **X-rays:** from the [RSNA Pediatric Bone Age Challenge 2017](https://www.rsna.org/rsnai/ai-image-challenge/RSNA-Pediatric-Bone-Age-Challenge-2017),
  through a [copy on Kaggle](https://www.kaggle.com/datasets/kmader/rsna-bone-age). RSNA allows academic, educational and
  other non-commercial use. The code's licence does not cover them.
- **Not published here:** X-rays from these datasets and trained weights.

> Halabi SS, Prevedello LM, Kalpathy-Cramer J, et al. The RSNA Pediatric Bone Age Machine Learning Challenge. *Radiology*
> 2019; 290(2):498-503. [doi:10.1148/radiol.2018180736](https://doi.org/10.1148/radiol.2018180736)
