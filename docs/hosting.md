# Put the demo online

The demo can run for free on [Hugging Face Spaces](https://huggingface.co/docs/hub/spaces-zerogpu). A free account needs a
verified email and has to be older than 30 days. `<user>` is your Hugging Face username. Run the commands from the repo
root with the virtual environment active.

1. Train the final model, or use its saved files. They have to be the files that were scored in
   [results/final_metrics.json](../results/final_metrics.json), otherwise the next step stops.
2. Download the example X-ray from
   [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:X-ray_of_a_hand_before_automatic_bone_age_calculation.jpg)
   (CC0) and save it as `data/demo/example_xray.jpg`.
3. Commit your changes and build the two folders. This uploads nothing:

   ```
   python hosting/build.py
   ```

4. Try the online version on your own computer first:

   ```
   python -m app.online
   ```

5. Sign in and upload the model to a private repository:

   ```
   hf auth login
   hf upload <user>/bone-age-xray-model outputs/hosting/model --private
   ```

6. Create the page and upload it:

   ```
   hf repos create <user>/bone-age-xray --type space --sdk gradio --flavor zero-a10g --env MODEL_REPO=<user>/bone-age-xray-model
   hf upload <user>/bone-age-xray outputs/hosting/space --type space
   ```

7. Let the page read the private model. On Hugging Face, open **Settings, Access Tokens** and create a fine-grained token.
   Choose **Custom** instead of a preset, select only `<user>/bone-age-xray-model`, and allow only reading its contents. Then
   open the settings of the page and add the token as a secret with the name `HF_TOKEN`. Never put it in a file of this
   project.

The page restarts and downloads the model. With the example X-ray and "Boy" it should answer 13 years 9 months, or very close
to it.

To update the page, commit, then repeat step 3 and the last command of step 6. The page is public, so anyone can upload to
it. It tells visitors not to upload a patient's X-ray, and deletes its copies of uploads after about 20 minutes.
