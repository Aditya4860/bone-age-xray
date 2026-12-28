# Data

This project uses three datasets. None of them is in the repo: `data/` and `cache/` are git-ignored and must stay that
way. The steps below recreate them.

Run the commands from the repo root with the virtual environment active. `<user>` is your Kaggle username.

| Dataset | Used for | Contents | Local path | Kaggle dataset |
| --- | --- | --- | --- | --- |
| RSNA training set | Training and the internal validation split | 12,611 PNGs and a CSV | `data/rsna_train/` | `kmader/rsna-bone-age` |
| RSNA validation set | Final test, scored once | 1,425 PNGs and a CSV | `data/rsna_val/` | `<user>/rsna-bone-age-validation`, private |
| Digital Hand Atlas | External test by ethnic group | Checked in Phase 5 | `data/dha/` | None, it stays on the laptop |

Inside a Kaggle notebook, a dataset is mounted at `/kaggle/input/datasets/<owner>/<name>/`. Older notebooks use
`/kaggle/input/<name>/`. The Kaggle configs list both, and the code uses the one that exists.

## RSNA training set

Source: [kmader/rsna-bone-age](https://www.kaggle.com/datasets/kmader/rsna-bone-age) on Kaggle, a copy of the RSNA 2017
Pediatric Bone Age Challenge data. It is a 10 GB download and needs about 20 GB of free disk while it unpacks.

```
kaggle datasets download kmader/rsna-bone-age -f boneage-training-dataset.csv -p data/rsna_train --unzip
kaggle datasets download kmader/rsna-bone-age -p data/rsna_train --unzip
```

The first command fetches only the labels (184 KB) and is a quick check that your Kaggle login works.

| Path inside `data/rsna_train/` | Contents |
| --- | --- |
| `boneage-training-dataset.csv` | 12,611 rows: `id`, `boneage` in months, `male` |
| `boneage-training-dataset/boneage-training-dataset/<id>.png` | 12,611 images |
| `boneage-test-dataset.csv`, `boneage-test-dataset/` | 200 challenge test images without bone ages, not used here |

## RSNA validation set

This is the final test set. Only `boneage.evaluate --final` may read its labels. The resize step reads its images but
never its labels. All tuning uses the internal split in `splits/train_val_split.csv`.

### Download and unpack

1. Open the [RSNA challenge page](https://www.rsna.org/rsnai/ai-image-challenge/RSNA-Pediatric-Bone-Age-Challenge-2017),
   download the validation set (1.1 GB) and save it as `data/downloads/Bone+Age+Validation+Set.zip`.
2. Unpack it. The zip holds a CSV and two more zips, so this takes three commands:

   ```
   python -m zipfile -e "data/downloads/Bone+Age+Validation+Set.zip" data/downloads/rsna_val_parts
   python -m zipfile -e "data/downloads/rsna_val_parts/Bone Age Validation Set/boneage-validation-dataset-1.zip" data/rsna_val
   python -m zipfile -e "data/downloads/rsna_val_parts/Bone Age Validation Set/boneage-validation-dataset-2.zip" data/rsna_val
   ```

3. Move `Validation Dataset.csv` from `data/downloads/rsna_val_parts/Bone Age Validation Set/` into `data/rsna_val/`, then
   delete `data/downloads/rsna_val_parts/`.

| Path inside `data/rsna_val/` | Contents |
| --- | --- |
| `Validation Dataset.csv` | Labels. Do not open them before the final evaluation |
| `boneage-validation-dataset-1/` | 800 images |
| `boneage-validation-dataset-2/` | 625 images |

The CSV has 1,425 rows and the columns `Image ID`, `male` and `Bone Age (months)`. The names differ from the training CSV, so
the loader for the final evaluation has to map them. Each image is `<Image ID>.png`, in either of the two folders. Every id
has exactly one image, and none of the ids are in the training set. Only the header and the id column were read to check this.

### Upload to Kaggle as a private dataset

1. Create `data/rsna_val/dataset-metadata.json` with this content:

   ```json
   {
     "title": "RSNA Bone Age Validation",
     "id": "<user>/rsna-bone-age-validation",
     "description": "Private copy of the RSNA Pediatric Bone Age Challenge validation set. Download page and terms: https://www.rsna.org/rsnai/ai-image-challenge/RSNA-Pediatric-Bone-Age-Challenge-2017. Citation: Halabi SS, Prevedello LM, Kalpathy-Cramer J, et al. The RSNA Pediatric Bone Age Machine Learning Challenge. Radiology 2019; 290(2):498-503.",
     "licenses": [{ "name": "other" }]
   }
   ```

   Keep the licence as `other`. Kaggle's own example uses CC0, which would be wrong for this data.
2. Upload it. The dataset is private unless you add `--public`, so leave that flag out:

   ```
   kaggle datasets create -p data/rsna_val --dir-mode zip
   ```

3. Open the dataset's page on Kaggle and check that it says Private and lists both image folders and the CSV.

## Digital Hand Atlas

Not needed until Phase 5. Source: [USC Image Processing and Informatics Lab](https://ipilab.usc.edu/BAAweb). The page
offers the whole atlas as one 7 GB download, or through a request form.

1. Ask the lab about terms of use through its [contact page](https://ipilab.usc.edu/contact/). See the licence section
   below for why.
2. Download the atlas into `data/downloads/` and unpack it into `data/dha/`. The external test runs on the laptop, so the
   atlas is not uploaded to Kaggle.

For each subject the site lists ethnic group (`ASI` Asian, `BLK` African American, `CAU` Caucasian, `HIS` Hispanic), sex,
age, date of birth, exam date, Tanner stage, height, weight, trunk height and two readings. It does not state the file
format, the label units or the number of images. Phase 5 checks those before any loader is written.

## Resized image cache

`boneage.preprocess` pads each image to a square with black, resizes it to 384 and 512 pixels and saves it as an 8-bit
grayscale PNG. It finds images by file name and never opens a label file.

| Where | Command | Images | Output |
| --- | --- | --- | --- |
| Laptop | `python -m boneage.preprocess` | Training only | `cache/<size>/rsna_train/<id>.png` |
| Laptop, for the final test | `python -m boneage.preprocess --config configs/prep_val.yaml` | Validation only | `cache/<size>/rsna_val/<id>.png` |
| Kaggle | the `boneage-prep` kernel | Training and validation | `rsna_train_<size>.tar` and `rsna_val_<size>.tar` |

Both also write `manifest.csv`, with a hash of each image's pixels, and `contact_sheet.png`, with 16 training images.
Locally they go to `outputs/prep_local/`.

The Kaggle run of 27 December 2026 took 14 minutes on a CPU and saved 1.8 GB. It has 12,611 training and 1,425 validation
images per size, and every training image matches the laptop's copy pixel for pixel.

The Kaggle kernel saves four archives instead of 28,072 loose files, because users report that Kaggle drops saved files
above 500 without an error. To rebuild the cache there:

```
python kaggle/pack.py kaggle/prep
kaggle kernels push -p kaggle/prep
```

The first command bundles the code into `kaggle/prep/bundle.py`, because a push uploads only one file. Before the first
push, set your own username in `kaggle/prep/kernel-metadata.json` and `configs/prep_kaggle.yaml`. Keep the kernel private.

## Licence terms

### RSNA training and validation sets

Both follow the
[RSNA terms of use](https://www.rsna.org/-/media/files/rsna/education/ai-resources-and-training/ai-image-challenge/rsna-2017-ai-challenge-terms-of-use-and-attribution_final.pdf):

- **Allowed:** academic research, education and other non-commercial purposes.
- **Not allowed:** any attempt to identify or contact the people in the images.
- **When sharing the data in any form:** link to the RSNA download page and cite the paper below.

> Halabi SS, Prevedello LM, Kalpathy-Cramer J, et al. The RSNA Pediatric Bone Age Machine Learning Challenge. Radiology
> 2019; 290(2):498-503.

The Kaggle copy of the training set lists its licence as "Other (specified in description)", but the description gives no
terms, so this project follows RSNA's.

The resized images in `cache/` and in the prep kernel's archives are made from this data, so the same terms apply. Keep
that kernel private, because its output includes the validation images.

### Digital Hand Atlas

The atlas pages state no licence, terms of use or citation (checked on 27 December 2026). That is not permission to share
it. Until the lab confirms its terms:

- use it only for this non-commercial project
- do not upload it anywhere, including to a private Kaggle dataset
- do not publish its images or per-subject rows, which include dates of birth and exam dates; publish group averages only

The paper that describes the atlas:

> Gertych A, Zhang A, Sayre J, Pospiech-Kurkowska S, Huang HK. Bone age assessment of children using a digital hand atlas.
> Computerized Medical Imaging and Graphics 2007; 31(4-5):322-331.
