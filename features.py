"""Image preprocessing for MobileNetV2 and the two histogram baselines."""

import numpy as np
from PIL import Image, ImageOps

_HISTOGRAM_SIZE = (128, 128)
_HISTOGRAM_BINS = 32


def preprocess_mobilenet(image, cfg) -> np.ndarray:
    rgb = _to_rgb(image)
    width, height = rgb.size

    short_side = int(cfg["resize_shorter_side"])
    crop_size = int(cfg["center_crop"])
    new_w = max(1, int(short_side * width / min(width, height)))
    new_h = max(1, int(short_side * height / min(width, height)))

    resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
    resized = _pad_to_crop(resized, crop_size)
    new_w, new_h = resized.size

    left = (new_w - crop_size) // 2
    top = (new_h - crop_size) // 2
    cropped = resized.crop((left, top, left + crop_size, top + crop_size))

    data = np.asarray(cropped, dtype=np.float32) / 255.0
    mean = np.asarray(cfg["mean"], dtype=np.float32)
    std = np.asarray(cfg["std"], dtype=np.float32)
    data = (data - mean) / std
    return np.transpose(data, (2, 0, 1))[None].astype(np.float32)


def rgb_histogram(image) -> np.ndarray:
    array = np.asarray(_to_rgb(image).resize(_HISTOGRAM_SIZE), dtype=np.uint8)
    vectors = []
    for channel in range(3):
        counts = np.histogram(array[:, :, channel], bins=_HISTOGRAM_BINS, range=(0, 256))[0]
        counts = counts.astype(np.float32)
        vectors.append(counts / max(1.0, float(counts.sum())))
    return np.concatenate(vectors).astype(np.float32)


def _to_rgb(image) -> Image.Image:
    if image is None:
        raise ValueError("Invalid image: no image was provided.")
    if not isinstance(image, Image.Image):
        raise ValueError("Invalid image: expected a PIL image.")
    try:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Invalid image: could not convert to RGB ({exc}).") from exc
    if rgb.width <= 0 or rgb.height <= 0:
        raise ValueError("Invalid image: zero-size image.")
    return rgb


def _pad_to_crop(image: Image.Image, crop_size: int) -> Image.Image:
    width, height = image.size
    if width >= crop_size and height >= crop_size:
        return image
    canvas = Image.new("RGB", (max(width, crop_size), max(height, crop_size)), (0, 0, 0))
    canvas.paste(image, ((canvas.width - width) // 2, (canvas.height - height) // 2))
    return canvas
