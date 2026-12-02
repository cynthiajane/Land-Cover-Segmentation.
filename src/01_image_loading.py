import cv2
import matplotlib.pyplot as plt
image_path = "dataset/satellite_image.png"

image = cv2.imread(image_path)
if image is None:
    print("Error: Image not found")
else:
    print("Image loaded successfully")
    print("Image dimensions:", image.shape)
print("Data type:", image.dtype)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

pixel = image[500, 500]

print("Pixel value:", pixel)
blue = pixel[0]
green = pixel[1]
red = pixel[2]

print("Blue intensity:", blue)
print("Green intensity:", green)
print("Red intensity:", red)
plt.imshow(image_rgb)
plt.title("Original Satellite Image")
plt.axis("off")
plt.show()
coordinates = [(100, 100), (500, 500), (900, 1400)]

for row, column in coordinates:
    pixel = image[row, column]
    print(f"Pixel at ({row}, {column}): {pixel}")
