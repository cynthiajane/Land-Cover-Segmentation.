
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# Load original image
image = cv2.imread("dataset/satellite_image.png")

if image is None:
    print("Error: Image not found")
    exit()

# Convert to HSV
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Create output directory
os.makedirs("outputs/masks", exist_ok=True)

# -----------------------------
# 1. VEGETATION MASK
# -----------------------------

green_lower = np.array([35, 40, 30])
green_upper = np.array([85, 255, 255])

vegetation_mask = cv2.inRange(hsv, green_lower, green_upper)

# -----------------------------
# 2. WATER MASK
# -----------------------------

water_lower = np.array([80, 40, 30])
water_upper = np.array([110, 255, 255])

water_mask = cv2.inRange(hsv, water_lower, water_upper)

# -----------------------------
# 3. BUILT-UP MASK
# -----------------------------

builtup_lower = np.array([0, 0, 100])
builtup_upper = np.array([180, 80, 255])

builtup_mask = cv2.inRange(hsv, builtup_lower, builtup_upper)

# -----------------------------
# 4. MORPHOLOGICAL REFINEMENT
# -----------------------------

kernel = np.ones((5, 5), np.uint8)

vegetation_refined = cv2.morphologyEx(
    vegetation_mask, cv2.MORPH_OPEN, kernel
)
vegetation_refined = cv2.morphologyEx(
    vegetation_refined, cv2.MORPH_CLOSE, kernel
)

water_refined = cv2.morphologyEx(
    water_mask, cv2.MORPH_OPEN, kernel
)
water_refined = cv2.morphologyEx(
    water_refined, cv2.MORPH_CLOSE, kernel
)

builtup_refined = cv2.morphologyEx(
    builtup_mask, cv2.MORPH_OPEN, kernel
)
builtup_refined = cv2.morphologyEx(
    builtup_refined, cv2.MORPH_CLOSE, kernel
)

# -----------------------------
# 5. SAVE REFINED MASKS
# -----------------------------

cv2.imwrite("outputs/masks/vegetation_mask.png", vegetation_refined)
cv2.imwrite("outputs/masks/water_mask.png", water_refined)
cv2.imwrite("outputs/masks/builtup_mask.png", builtup_refined)

print("All refined masks saved successfully!")

# -----------------------------
# 6. DISPLAY RESULTS
# -----------------------------

titles = ["Vegetation", "Water", "Built-up"]
masks = [vegetation_refined, water_refined, builtup_refined]

plt.figure(figsize=(14, 5))

for i in range(3):
    plt.subplot(1, 3, i + 1)
    plt.imshow(masks[i], cmap="gray")
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()
