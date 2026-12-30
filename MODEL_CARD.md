# Model card: bone age from hand X-rays

> **This model is a learning project, not a medical device. It is not for clinical use.** Do not use it to make decisions
> about anyone's health.

## The model

| Part | Details |
| --- | --- |
| Input | One X-ray of a child's left hand, and the child's sex |
| Output | Estimated bone age in months |
| Network | ConvNeXt-Tiny (`convnext_tiny.in12k_ft_in1k` from `timm`) on 512-pixel images, with the sex as a second input |
| Estimate | Average over five slightly moved copies of the X-ray |
| Settings | [configs/run4.yaml](configs/run4.yaml) and [configs/final.yaml](configs/final.yaml) |
| Weights | Not published, but you can try the model in the [online demo](https://huggingface.co/spaces/Aditya4860/bone-age-xray) |

## Intended use

- **Made for:** learning how to train and test a medical imaging model honestly, and showing the result.
- **Not made for:** diagnosis, treatment, deciding someone's legal age, or any other decision about a real person.
- **Not suitable for:** adults, right hands, other body parts, or pictures that are not X-rays. The model was not trained or
  tested on them, but still gives an age. The demo's warning catches many wrong pictures, but not all.

## Training data

11,349 X-rays from the RSNA Pediatric Bone Age Challenge 2017, and 1,262 more for choosing between models. RSNA says the
data was developed by Stanford University and the University of Colorado, and that several expert observers annotated it.
Each X-ray comes with the child's sex and bone age, and nothing else. Few of the children are very young.

RSNA allows academic, educational and other non-commercial use. [docs/data.md](docs/data.md) has the terms and the paper to
cite.

## Results

Scored once on the 1,425 X-rays of the official RSNA validation set, on 29 December 2026, after the model was final.

| Group | X-rays | Average error | Leans | Baseline's error |
| --- | --- | --- | --- | --- |
| All | 1,425 | **6.14 months** | 0.1 too old | 32.72 months |
| Girls | 652 | 6.53 months | 0.7 too young | 31.23 months |
| Boys | 773 | 5.81 months | 0.7 too old | 33.98 months |
| 0-5 years | 94 | 7.19 months | 5.1 too old | 89.26 months |
| 5-10 years | 394 | 6.86 months | 1.4 too old | 36.01 months |
| 10-15 years | 809 | 5.82 months | 0.8 too young | 19.92 months |
| 15 years and over | 128 | 5.15 months | 2.3 too young | 61.98 months |

- The 95% range of the average error is 5.85 to 6.43 months. The goal was under 6, so the model just misses it.
- 87% of the estimates are within 12 months of the true bone age. The largest error is 45 months.
- "Leans" is the average of predicted minus true age, in months. The baseline always guesses the average age for the
  child's sex.

![Average error by age, with 95% range](results/figures/final_age_bands.png)

## Known weaknesses

- **Age:** children under 5 are estimated 5.1 months too old on average, and teenagers of 15 and over 2.3 months too young.
- **Sex:** the average error is larger for girls than for boys, 6.53 against 5.81 months.
- **Letters on the film:** erasing the letters beside the hand moves the estimate by 0.9 months on average and by up to 7.7.
  They should not matter.
- **Single estimates:** the average hides large misses. About 1 in 8 estimates is more than a year off.

## Not tested

- **Other hospitals and machines.** The training and test X-rays come from the same collection.
- **Ethnic groups.** The data does not record them, so the model may be less accurate for some groups without anyone
  knowing. A test on the Digital Hand Atlas is planned, and needs its owners' permission first.
- **Children with bone diseases or injuries.** The data does not mark them.
