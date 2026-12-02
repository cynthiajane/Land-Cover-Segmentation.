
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


kernel_sizes = [3, 5, 9]

plt.figure(figsize=(12, 10))

for i, size in enumerate(kernel_sizes):
    kernel = np.ones((size, size), np.uint8)

    opened = cv2.morphologyEx(
        vegetation_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    plt.subplot(3, 2, 2*i + 1)
    plt.imshow(opened, cmap="gray")
    plt.title(f"Opening - {size}x{size}")
    plt.axis("off")

    closed = cv2.morphologyEx(
        vegetation_mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    plt.subplot(3, 2, 2*i + 2)
    plt.imshow(closed, cmap="gray")
    plt.title(f"Closing - {size}x{size}")
    plt.axis("off")

plt.tight_layout()
plt.show()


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
