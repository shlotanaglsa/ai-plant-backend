import numpy as np
from PIL import Image


def estimate_plant_color_ratio(image: Image.Image) -> float:
    resized = image.convert("RGB").resize((256, 256))
    rgb = np.asarray(resized, dtype=np.int16)
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    green_mask = (g > r + 10) & (g > b + 5) & (g > 40)
    yellow_green_mask = (g > 70) & (r > 70) & (np.abs(r - g) < 45) & (b < 90)
    plant_mask = green_mask | yellow_green_mask

    total_pixels = plant_mask.size
    return float(np.count_nonzero(plant_mask) / total_pixels) if total_pixels else 0.0
