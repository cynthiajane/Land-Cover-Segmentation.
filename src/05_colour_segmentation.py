import cv2
import matplotlib.pyplot as plt

# Load the original image
image = cv2.imread("dataset/satellite_image.png")

# Convert BGR to HSV
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Vegetation colour range
green_lower = (35, 40, 30)
green_upper = (85, 255, 255)

vegetation_mask = cv2.inRange(hsv, green_lower, green_upper)

# Water colour range
water_lower = (80, 40, 30)
water_upper = (110, 255, 255)

water_mask = cv2.inRange(hsv, water_lower, water_upper)

# Display the results
plt.figure(figsize=(12, 6))

plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(vegetation_mask, cmap="gray")
plt.title("Vegetation Mask")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(water_mask, cmap="gray")
plt.title("Water Mask")
plt.axis("off")

plt.tight_layout()
plt.show()