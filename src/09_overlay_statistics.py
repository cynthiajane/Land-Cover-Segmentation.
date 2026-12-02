import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# 1. Load image
image = cv2.imread("dataset/satellite_image.png")

if image is None:
    raise FileNotFoundError("Image not found")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# 2. Generate initial class masks
water = cv2.inRange(
    hsv,
    np.array([80, 40, 30]),
    np.array([110, 255, 255])
)

vegetation = cv2.inRange(
    hsv,
    np.array([35, 40, 30]),
    np.array([85, 255, 255])
)

builtup = cv2.inRange(
    hsv,
    np.array([0, 0, 100]),
    np.array([180, 80, 255])
)

# 3. Remove small noise using morphological opening
kernel = np.ones((5, 5), np.uint8)

water = cv2.morphologyEx(water, cv2.MORPH_OPEN, kernel)
vegetation = cv2.morphologyEx(
    vegetation, cv2.MORPH_OPEN, kernel
)
builtup = cv2.morphologyEx(
    builtup, cv2.MORPH_OPEN, kernel
)

# 4. Create mutually exclusive class labels
# Priority: built-up, vegetation, water
height, width = water.shape
segmentation = np.zeros((height, width), dtype=np.uint8)

segmentation[builtup == 255] = 1
segmentation[vegetation == 255] = 2
segmentation[water == 255] = 3

# 5. Assign colours to each class
# 0 = Other, 1 = Built-up, 2 = Vegetation, 3 = Water
colour_map = np.array([
    [120, 120, 120],  # Other - Grey
    [255, 0, 0],      # Built-up - Red
    [0, 255, 0],      # Vegetation - Green
    [0, 0, 255]       # Water - Blue
], dtype=np.uint8)

segmented_rgb = colour_map[segmentation]

# 6. Generate overlay
overlay = cv2.addWeighted(
    image_rgb, 0.6,
    segmented_rgb, 0.4,
    0
)

# 7. Calculate class-wise pixel percentages
total_pixels = height * width

classes = {
    "Other": 0,
    "Built-up": 1,
    "Vegetation": 2,
    "Water": 3
}

print("\nLAND COVER STATISTICS")
print("-----------------------------")

for name, label in classes.items():
    pixel_count = np.count_nonzero(segmentation == label)
    percentage = (pixel_count / total_pixels) * 100

    print(f"{name}: {percentage:.2f}%")

# 8. Save outputs
other_mask = np.where(segmentation == 0, 255, 0).astype(np.uint8)

cv2.imwrite("outputs/masks/other_mask.png", other_mask)
os.makedirs("outputs/segmented", exist_ok=True)
os.makedirs("outputs/graphs", exist_ok=True)

cv2.imwrite(
    "outputs/segmented/final_segmentation.png",
    cv2.cvtColor(segmented_rgb, cv2.COLOR_RGB2BGR)
)

cv2.imwrite(
    "outputs/segmented/segmentation_overlay.png",
    cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
)

# 9. Display results
plt.figure(figsize=(15, 6))

plt.subplot(1, 3, 1)
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(segmented_rgb)
plt.title("Final Segmentation")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(overlay)
plt.title("Segmentation Overlay")
plt.axis("off")

plt.tight_layout()
plt.savefig(
    "outputs/graphs/final_results.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# 10. Generate class-wise coverage graph

class_names = []
class_percentages = []

statistics = {}

for name, label in classes.items():
    pixel_count = np.count_nonzero(segmentation == label)
    percentage = (pixel_count / total_pixels) * 100

    statistics[name] = percentage

    print(f"{name}: {percentage:.2f}%")

    class_names.append(name)
    class_percentages.append(percentage)

plt.figure(figsize=(9, 5))

bars = plt.bar(
    class_names,
    class_percentages
)

plt.title("Land Cover Class Distribution")
plt.xlabel("Land Cover Classes")
plt.ylabel("Pixel Coverage (%)")
plt.ylim(0, 100)

for bar, percentage in zip(bars, class_percentages):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{percentage:.2f}%",
        ha="center"
    )

plt.tight_layout()
plt.savefig(
    "outputs/graphs/class_distribution.png",
    dpi=300
)

plt.show()

# 10. Generate land-cover statistics graph

plt.figure(figsize=(9, 5))

plt.bar(
    statistics.keys(),
    statistics.values()
)

plt.title("Land Cover Distribution")
plt.xlabel("Land Cover Class")
plt.ylabel("Area Percentage (%)")

plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig("outputs/graphs/land_cover_statistics.png", dpi=300)

plt.show()

import csv

with open("outputs/land_cover_statistics.csv", "w", newline="") as file:
    writer = csv.writer(file)

    writer.writerow(["Land Cover Class", "Percentage"])

    for name, label in classes.items():
        pixel_count = np.count_nonzero(segmentation == label)
        percentage = (pixel_count / total_pixels) * 100

        writer.writerow([name, round(percentage, 2)])

print("Statistics saved successfully!")