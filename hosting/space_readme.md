---
title: Bone Age from a Hand X-Ray
emoji: 🦴
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: {gradio}
python_version: "{python}"
app_file: start.py
license: mit
short_description: A learning project, not a medical device
---

# Bone age from a hand X-ray

> **This is a learning project, not a medical device. It is not for clinical use.** Do not use it to make decisions about
> anyone's health.

Upload an X-ray of a child's left hand and choose the sex. The page estimates the bone age and shows which areas moved the
estimate most. On 1,425 test X-rays, the estimate was {error:.1f} months off on average.

**Uploads go to Hugging Face, which runs this page.** Don't upload a patient's X-ray, or a picture with a name or other
personal details on it.

- **How it was built and tested:** [github.com/Aditya4860/bone-age-xray](https://github.com/Aditya4860/bone-age-xray)
- **What the model is and isn't for:** [model card](https://github.com/Aditya4860/bone-age-xray/blob/main/MODEL_CARD.md)
- **Example X-ray:**
  [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:X-ray_of_a_hand_before_automatic_bone_age_calculation.jpg),
  by Mikael Häggström (CC0)
- **Training data:** RSNA Pediatric Bone Age Challenge 2017, for non-commercial use. Halabi SS, Prevedello LM,
  Kalpathy-Cramer J, et al. The RSNA Pediatric Bone Age Machine Learning Challenge. *Radiology* 2019; 290(2):498-503.

Built from commit `{commit}`.
