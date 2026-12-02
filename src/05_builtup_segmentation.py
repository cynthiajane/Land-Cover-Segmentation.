import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread("dataset/satellite_image.png")

if image is None:
    print("Error: Image not found")
    exit()

hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

h, s, v = cv2.split(hsv)

print("Image loaded:", image.shape)
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(s, cmap="gray")
plt.title("Saturation Channel")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(v, cmap="gray")
plt.title("Brightness Channel")
plt.axis("off")

plt.tight_layout()
plt.show()