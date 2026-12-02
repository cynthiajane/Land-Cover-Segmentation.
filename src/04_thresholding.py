import cv2
import matplotlib.pyplot as plt

image = cv2.imread("dataset/satellite_image.png")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
threshold_value = 100

ret, binary_image = cv2.threshold(
    gray,
    threshold_value,
    255,
    cv2.THRESH_BINARY
)
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(gray, cmap="gray")
plt.title("Original Grayscale")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(binary_image, cmap="gray")
plt.title("Binary Image (Threshold = 100)")
plt.axis("off")

plt.tight_layout()
plt.show()
thresholds = [50, 100, 150, 200]

plt.figure(figsize=(12, 8))

for i, value in enumerate(thresholds):
    ret, result = cv2.threshold(
        gray, value, 255, cv2.THRESH_BINARY
    )

    plt.subplot(2, 2, i + 1)
    plt.imshow(result, cmap="gray")
    plt.title(f"Threshold = {value}")
    plt.axis("off")

plt.tight_layout()
plt.show()