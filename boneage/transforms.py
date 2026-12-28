import albumentations as A
import cv2

from boneage.config import RunConfig, View


def prepare_steps(config: RunConfig) -> list[A.BasicTransform]:
    steps: list[A.BasicTransform] = []
    if config.image_size != config.cache_size:
        steps.append(A.Resize(config.image_size, config.image_size, interpolation=cv2.INTER_AREA))
    if config.clahe:
        clip_range = (config.clahe_clip_limit, config.clahe_clip_limit)
        steps.append(A.CLAHE(clip_limit=clip_range, tile_grid_size=(config.clahe_grid, config.clahe_grid), p=1.0))
    return steps


def augment_steps(config: RunConfig) -> list[A.BasicTransform]:
    shift = (-config.shift_limit, config.shift_limit)
    steps: list[A.BasicTransform] = [
        A.Affine(
            translate_percent={"x": shift, "y": shift},
            scale=(1 - config.scale_limit, 1 + config.scale_limit),
            keep_ratio=True,
            rotate=(-config.rotate_limit, config.rotate_limit),
            fill=0,
            p=1.0,
        ),
        A.RandomBrightnessContrast(
            brightness_limit=config.brightness_limit, contrast_limit=config.contrast_limit, p=1.0
        ),
    ]
    if config.horizontal_flip:
        steps.append(A.HorizontalFlip(p=0.5))
    return steps


def normalise_step(config: RunConfig) -> A.BasicTransform:
    return A.Normalize(mean=(config.pixel_mean,), std=(config.pixel_std,))


def train_transform(config: RunConfig) -> A.Compose:
    """Random augmentation. Every data-loading worker must call `set_random_seed`, or all workers repeat each other."""
    return A.Compose([*prepare_steps(config), *augment_steps(config), normalise_step(config)], seed=config.seed)


def eval_transform(config: RunConfig) -> A.Compose:
    return A.Compose([*prepare_steps(config), normalise_step(config)])


def view_transform(config: RunConfig, view: View) -> A.Compose:
    """The evaluation pipeline for one fixed view. The original view gives exactly what `eval_transform` gives."""
    if view == View():
        return eval_transform(config)
    move = A.Affine(
        translate_percent={"x": (view.shift_x, view.shift_x), "y": (view.shift_y, view.shift_y)},
        scale=(view.scale, view.scale),
        keep_ratio=True,
        rotate=(0, 0),
        fill=0,
        p=1.0,
    )
    return A.Compose([*prepare_steps(config), move, normalise_step(config)])
