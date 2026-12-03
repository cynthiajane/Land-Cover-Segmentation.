
import cv2
import numpy as np


def segment_image(
    image_rgb,
    vegetation_h=(35, 85),
    water_h=(80, 110),
    builtup_s=80,
    builtup_v=100,
    kernel_size=5,
    use_opening=True,
    use_closing=True
):
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)

    # Generate class masks
    water_mask = cv2.inRange(
        hsv,
        np.array([water_h[0], 40, 30]),
        np.array([water_h[1], 255, 255])
    )

    vegetation_mask = cv2.inRange(
        hsv,
        np.array([vegetation_h[0], 40, 30]),
        np.array([vegetation_h[1], 255, 255])
    )

    builtup_mask = cv2.inRange(
        hsv,
        np.array([0, 0, builtup_v]),
        np.array([180, builtup_s, 255])
    )

    # Morphological refinement
    kernel = np.ones((kernel_size, kernel_size), np.uint8)

    def clean_mask(mask):
        if use_opening:
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_OPEN, kernel
            )

        if use_closing:
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, kernel
            )

        return mask

    water_mask = clean_mask(water_mask)
    vegetation_mask = clean_mask(vegetation_mask)
    builtup_mask = clean_mask(builtup_mask)

    # Create mutually exclusive class labels
    height, width = water_mask.shape
    labels = np.zeros((height, width), dtype=np.uint8)

    # Later assignments take priority in overlapping regions
    labels[builtup_mask > 0] = 1
    labels[vegetation_mask > 0] = 2
    labels[water_mask > 0] = 3

    # Class colours: Other=Grey, Built-up=Red,
    # Vegetation=Green, Water=Blue
    colour_map = np.array([
        [120, 120, 120],
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255]
    ], dtype=np.uint8)

    segmented_rgb = colour_map[labels]

    overlay = cv2.addWeighted(
        image_rgb, 0.6,
        segmented_rgb, 0.4,
        0
    )

    # Mutually exclusive masks
    masks = {
        "Other": np.where(labels == 0, 255, 0).astype(np.uint8),
        "Built-up": np.where(labels == 1, 255, 0).astype(np.uint8),
        "Vegetation": np.where(labels == 2, 255, 0).astype(np.uint8),
        "Water": np.where(labels == 3, 255, 0).astype(np.uint8)
    }

    # Calculate statistics
    total_pixels = height * width
    statistics = {}

    for name, label in [
        ("Other", 0),
        ("Built-up", 1),
        ("Vegetation", 2),
        ("Water", 3)
    ]:
        pixel_count = int(np.count_nonzero(labels == label))

        statistics[name] = {
            "pixels": pixel_count,
            "percentage": round(
                (pixel_count / total_pixels) * 100, 2
            )
        }

    return {
        "segmentation": segmented_rgb,
        "overlay": overlay,
        "masks": masks,
        "statistics": statistics,
        "labels": labels
    }
