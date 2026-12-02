import cv2
import matplotlib.pyplot as plt

image = cv2.imread("dataset/satellite_image.png")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
histogram = cv2.calcHist(
    [gray],
    [0],
    None,
    [256],
    [0, 256]
)
plt.figure(figsize=(10, 5))

plt.plot(histogram)

plt.title("Grayscale Histogram")
plt.xlabel("Pixel Intensity")
plt.ylabel("Number of Pixels")

plt.xlim([0, 256])
plt.show()
colors = ('b', 'g', 'r')

plt.figure(figsize=(10, 5))

for i, color in enumerate(colors):
    hist = cv2.calcHist([image], [i], None, [256], [0, 256])
    plt.plot(hist, color=color)

plt.title("RGB Channel Histograms")
plt.xlabel("Intensity")
plt.ylabel("Number of Pixels")

plt.xlim([0, 256])
plt.show()