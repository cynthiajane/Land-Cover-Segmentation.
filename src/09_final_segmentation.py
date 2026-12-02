
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. Load image
image = cv2.imread("dataset/satellite_image.png")

if image is None:
    raise FileNotFoundError("Image not found!")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# 2. Create individual class masks

# Vegetation: green regions
vegetation_mask = cv2.inRange(
    hsv,
    np.array([35, 40, 30]),
    np.array([84, 255, 255])
)

# Water: blue-green regions
water_mask = cv2.inRange(
    hsv,
    np.array([85, 40, 30]),
    np.array([110, 255, 255])
)

# Built-up: low saturation and sufficient brightness
builtup_mask = cv2.inRange(
    hsv,
    np.array([0, 0, 100]),
    np.array([180, 80, 255])
)

# 3. Morphological refinement
kernel = np.ones((5, 5), np.uint8)

def clean_mask(mask):
    opened = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )
    closed = cv2.morphologyEx(
        opened, cv2.MORPH_CLOSE, kernel
    )
    return closed

vegetation_mask = clean_mask(vegetation_mask)
water_mask = clean_mask(water_mask)
builtup_mask = clean_mask(builtup_mask)


# 4. Analyse mask overlap

water = water_mask > 0
vegetation = vegetation_mask > 0
builtup = builtup_mask > 0

print("\nMASK OVERLAP ANALYSIS")
print("----------------------------")

print("Water pixels:", np.count_nonzero(water))
print("Vegetation pixels:", np.count_nonzero(vegetation))
print("Built-up pixels:", np.count_nonzero(builtup))

print("\nOverlapping pixels:")
print("Water + Vegetation:",
      np.count_nonzero(water & vegetation))

print("Water + Built-up:",
      np.count_nonzero(water & builtup))

print("Vegetation + Built-up:",
      np.count_nonzero(vegetation & builtup))

print("All three classes:",
      np.count_nonzero(water & vegetation & builtup))


# 4. Create final multi-class map
# Class priority: water > vegetation > built-up

segmentation = np.zeros(image.shape, dtype=np.uint8)

# Other / unclassified = grey
segmentation[:] = [128, 128, 128]

# Built-up = red
segmentation[builtup_mask > 0] = [255, 0, 0]

# Vegetation = green
segmentation[vegetation_mask > 0] = [0, 255, 0]

# Water = blue
segmentation[water_mask > 0] = [0, 0, 255]

# 5. Calculate pixel coverage
total_pixels = image.shape[0] * image.shape[1]

classes = {
    "Water": water_mask,
    "Vegetation": vegetation_mask,
    "Built-up": builtup_mask
}

print("\nCLASS COVERAGE")
print("-------------------------")

for name, mask in classes.items():
    percentage = (
        np.count_nonzero(mask) / total_pixels
    ) * 100

    print(f"{name}: {percentage:.2f}%")

# 6. Save outputs
os.makedirs("outputs/masks", exist_ok=True)
os.makedirs("outputs/segmented", exist_ok=True)

cv2.imwrite("outputs/masks/water_final.png", water_mask)
cv2.imwrite("outputs/masks/vegetation_final.png", vegetation_mask)
cv2.imwrite("outputs/masks/builtup_final.png", builtup_mask)

cv2.imwrite(
    "outputs/segmented/final_segmentation.png",
    cv2.cvtColor(segmentation, cv2.COLOR_RGB2BGR)
)

# 7. Display results
plt.figure(figsize=(16, 10))

images = [
    (image_rgb, "Original Image"),
    (water_mask, "Water Mask"),
    (vegetation_mask, "Vegetation Mask"),
    (builtup_mask, "Built-up Mask"),
    (segmentation, "Final Segmentation Map")
]

for i, (img, title) in enumerate(images):
    plt.subplot(2, 3, i + 1)

    if len(img.shape) == 2:
        plt.imshow(img, cmap="gray")
    else:
        plt.imshow(img)

    plt.title(title)
    plt.axis("off")

plt.tight_layout()
plt.show()
