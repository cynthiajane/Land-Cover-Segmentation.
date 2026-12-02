import cv2
import matplotlib.pyplot as plt

# Load image
image = cv2.imread("dataset/satellite_image.png")

# Convert BGR to RGB
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Convert to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Convert to HSV
hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Separate HSV channels
hue, saturation, value = cv2.split(hsv_image)

# Display images
plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(rgb_image)
plt.title("Original RGB")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(gray_image, cmap="gray")
plt.title("Grayscale")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(hue, cmap="gray")
plt.title("Hue")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.imshow(saturation, cmap="gray")
plt.title("Saturation")
plt.axis("off")

plt.subplot(2, 3, 5)
plt.imshow(value, cmap="gray")
plt.title("Value")
plt.axis("off")

plt.tight_layout()
plt.show()