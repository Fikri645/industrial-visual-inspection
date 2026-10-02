import base64
import io

import numpy as np
from PIL import Image, ImageOps


def heat_overlay(image, amap, scale):
    """Shared validation-derived color scale; never normalize per upload."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((1200, 1200))
    resized = np.asarray(Image.fromarray(amap.astype(np.float32)).resize(image.size, Image.Resampling.BILINEAR))
    strength = np.clip(resized / max(scale, 1e-8), 0, 2) / 2
    positions = [0, .25, .5, .75, 1.]
    colors = np.array([[18, 43, 68], [18, 114, 140], [33, 189, 158], [255, 190, 71], [243, 66, 54]])
    rgb = np.stack([np.interp(strength, positions, colors[:, c]) for c in range(3)], axis=-1)
    alpha = (.12 + .56 * strength)[..., None]
    overlay = np.asarray(image) * (1-alpha) + rgb * alpha
    return image, Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)), float(np.mean(resized > scale))


def encode_image(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
