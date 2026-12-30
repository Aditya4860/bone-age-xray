import argparse
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import torch
from gradio.data_classes import ImageData

from boneage.config import load_final_config, load_machine_config
from boneage.ensemble import member_checkpoint
from boneage.evaluate import DEFAULT_FINAL
from boneage.predict import BoneAgePredictor, Estimate
from boneage.train import DEFAULT_MACHINE

HOST = "127.0.0.1"
PORT = 7860
MAX_UPLOAD = "50mb"
CLEAN_EVERY_SECONDS = 600
MONTHS_PER_YEAR = 12
OLDEST_YEARS = 19
TICK_YEARS = 3
SEXES = {"Girl": False, "Boy": True}
STYLE = Path(__file__).with_name("style.css")

TITLE = "Bone age from a hand X-ray"
WARNING = (
    "**This is a learning project, not a medical device.** It is not for clinical use. "
    "Do not use it to make decisions about anyone's health."
)
WAITING = "<p class='waiting'>Add an X-ray of a child's left hand and choose the sex. The estimate appears here.</p>"
HEAT_LABEL = "Brighter areas moved the estimate most"
EXAMPLE_LABEL = "No X-ray at hand? Use the example"
CAUTION = (
    "This picture is in colour, or no clear hand stands out in it. "
    "If it is not an X-ray of one hand, ignore the estimate."
)
NO_XRAY = "Add an X-ray first."
NO_SEX = "Choose girl or boy first. The estimate depends on it."
UNREADABLE = "This file can't be used. Choose a PNG or JPG picture of up to 50 megapixels."


@dataclass(frozen=True)
class FinalScore:
    """What the final test found, for the text on the page. `young_bias` is the average lean under 5 years."""

    images: int
    error: float
    young_bias: float


@dataclass(frozen=True)
class Hosting:
    """What differs between the page on this computer and the page online."""

    keep_copies_seconds: int
    closing_lines: str
    upload_warning: str | None = None
    example: tuple[str, str] | None = None


THIS_COMPUTER = Hosting(
    keep_copies_seconds=3600,
    closing_lines=(
        "- Uploads stay on this computer. Temporary copies are deleted after about an hour, or when you stop the app."
    ),
)


def load_final_score(path: Path) -> FinalScore:
    metrics = json.loads(path.read_text(encoding="utf-8"))
    model = metrics["final_model"]
    return FinalScore(metrics["images"], model["mae"], model["groups"]["0-5 years"]["bias"])


def note(text: str) -> str:
    return f"<p class='note'>{text}</p>"


def count(number: int, unit: str) -> str:
    return f"{number} {unit}" if number == 1 else f"{number} {unit}s"


def age_text(months: float) -> str:
    years, rest = divmod(max(round(months), 0), MONTHS_PER_YEAR)
    return f"{count(years, 'year')} {count(rest, 'month')}"


def ruler_position(months: float) -> float:
    """Return a place on the ruler in percent. Ages beyond its ends stay at the end."""
    return round(100 * float(np.clip(months / (OLDEST_YEARS * MONTHS_PER_YEAR), 0, 1)), 2)


def draw_ruler(months: float, error: float) -> str:
    low, high = ruler_position(months - error), ruler_position(months + error)
    ticks = "".join(
        f"<span class='tick' style='left:{ruler_position(year * MONTHS_PER_YEAR)}%'>{year}</span>"
        for year in range(0, OLDEST_YEARS, TICK_YEARS)
    )
    return (
        f"<div class='ruler' role='img' aria-label='{age_text(months)} on a scale from 0 to {OLDEST_YEARS} years'>"
        f"<span class='band' style='left:{low}%;width:{round(high - low, 2)}%'></span>"
        f"<span class='mark' style='left:{ruler_position(months)}%'></span>{ticks}</div>"
        "<p class='unit'>Bone age in years</p>"
    )


def describe(estimate: Estimate, score: FinalScore) -> str:
    months = max(round(estimate.months), 0)
    return (
        f"{'' if estimate.plausible else note(CAUTION)}"
        f"<p class='age'>{age_text(estimate.months)}</p><p class='months'>{count(months, 'month')} in total</p>"
        f"{draw_ruler(estimate.months, score.error)}"
        f"<p>On {score.images:,} test X-rays, the estimate was {score.error:.1f} months off on average. "
        "The shaded band shows that typical error. Single estimates can be further off.</p>"
    )


def limits_text(score: FinalScore, hosting: Hosting) -> str:
    return (
        "### Know before you trust it\n"
        f"- It only knows children's hands, up to {OLDEST_YEARS} years, and gives adults an age in that range too.\n"
        f"- Children under 5 are estimated {score.young_bias:.0f} months too old on average.\n"
        "- Letters on the film can change the estimate: by about 1 month on average in our tests, and by up to 8.\n"
        f"{hosting.closing_lines}"
    )


def uploaded_file(upload: ImageData | None) -> str | None:
    """Hand over the upload as it is. Gradio's own step would stop at broken files with a technical message."""
    return upload.path if upload else None


def make_responder(
    estimate: Callable[[Path, bool], Estimate], score: FinalScore
) -> Callable[[str | None, str | None], tuple[str, np.ndarray | None]]:
    """Connect the model to the page. Missing or unreadable input gives a note instead of an estimate."""

    def respond(xray: str | None, sex: str | None) -> tuple[str, np.ndarray | None]:
        if xray is None:
            return note(NO_XRAY), None
        if sex not in SEXES:
            return note(NO_SEX), None
        try:
            result = estimate(Path(xray), SEXES[sex])
        except FileNotFoundError:
            return note(UNREADABLE), None
        return describe(result, score), result.picture

    return respond


def build_page(
    estimate: Callable[[Path, bool], Estimate], score: FinalScore, hosting: Hosting = THIS_COMPUTER
) -> gr.Blocks:
    cleaning = (CLEAN_EVERY_SECONDS, hosting.keep_copies_seconds)
    with gr.Blocks(title=TITLE, analytics_enabled=False, delete_cache=cleaning) as page:
        gr.Markdown(f"# {TITLE}", elem_id="title")
        gr.Markdown(WARNING, elem_id="warning")
        if hosting.upload_warning:
            gr.Markdown(hosting.upload_warning, elem_id="upload-warning")
        with gr.Row():
            with gr.Column():
                xray = gr.Image(
                    type="filepath", image_mode=None, sources=["upload"], label="X-ray, PNG or JPG", height=380
                )
                xray.preprocess = uploaded_file
                example_button = gr.Button(EXAMPLE_LABEL, visible=hosting.example is not None)
                sex = gr.Radio(list(SEXES), label="Sex of the child")
                button = gr.Button("Estimate bone age", variant="primary")
            with gr.Column():
                answer = gr.HTML(WAITING, elem_id="answer")
                picture = gr.Image(label=HEAT_LABEL, interactive=False, height=380, buttons=["fullscreen"])
        gr.Markdown(limits_text(score, hosting), elem_id="limits")
        button.click(make_responder(estimate, score), [xray, sex], [answer, picture], api_name="estimate")
        example_button.click(lambda: hosting.example, None, [xray, sex], api_visibility="private")
        gr.on([xray.change, sex.change], lambda: (WAITING, None), None, [answer, picture], api_visibility="private")
    return page


def make_theme() -> gr.themes.Base:
    """Use only fonts that are already on the computer, so the page loads nothing from the internet."""
    return gr.themes.Base(
        primary_hue="blue", neutral_hue="slate", font=["Segoe UI", "system-ui", "sans-serif"], font_mono=["monospace"]
    )


def launch_options() -> dict[str, Any]:
    return {
        "share": False,
        "show_error": True,
        "theme": make_theme(),
        "css_paths": STYLE,
        "footer_links": [],
        "run_history": False,
        "enable_monitoring": False,
    }


@contextmanager
def upload_folder(path: Path) -> Iterator[None]:
    """Keep Gradio's copies of uploads in `path`. It is emptied at the start too, in case the app was killed before."""
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)
    os.environ["GRADIO_TEMP_DIR"] = str(path)
    try:
        yield
    finally:
        shutil.rmtree(path, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Open the demo page on this computer.")
    parser.add_argument("--config", type=Path, default=DEFAULT_FINAL)
    parser.add_argument("--machine", type=Path, default=DEFAULT_MACHINE)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--port", type=int, default=PORT)
    arguments = parser.parse_args()
    config, machine = load_final_config(arguments.config), load_machine_config(arguments.machine)
    missing = [str(path) for name in config.members if not (path := member_checkpoint(name, machine)).is_file()]
    if missing:
        parser.error(f"train the final model first, these files are missing: {', '.join(missing)}")
    predictor = BoneAgePredictor(config, machine, torch.device(arguments.device))
    with upload_folder(Path(tempfile.gettempdir()) / f"boneage_demo_{arguments.port}"):
        build_page(predictor.estimate, load_final_score(config.metrics_json)).launch(
            server_name=HOST, server_port=arguments.port, max_file_size=MAX_UPLOAD, **launch_options()
        )


if __name__ == "__main__":
    main()
