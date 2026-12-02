
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the original image
image = cv2.imread("dataset/satellite_image.png")

# Convert to HSV
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Create an initial vegetation mask
lower_green = np.array([35, 40, 30])
upper_green = np.array([85, 255, 255])

vegetation_mask = cv2.inRange(hsv, lower_green, upper_green)

# Create a 5x5 kernel
kernel = np.ones((5, 5), np.uint8)

# Apply morphological operations
erosion = cv2.erode(vegetation_mask, kernel, iterations=1)
dilation = cv2.dilate(vegetation_mask, kernel, iterations=1)
opening = cv2.morphologyEx(vegetation_mask, cv2.MORPH_OPEN, kernel)
closing = cv2.morphologyEx(vegetation_mask, cv2.MORPH_CLOSE, kernel)

# Display results
titles = ["Original Mask", "Erosion", "Dilation", "Opening", "Closing"]
images = [vegetation_mask, erosion, dilation, opening, closing]

plt.figure(figsize=(14, 8))

for i in range(5):
    plt.subplot(2, 3, i + 1)
    plt.imshow(images[i], cmap="gray")
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()
