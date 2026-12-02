
import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.cluster import KMeans

# 1. Load image
image = cv2.imread("dataset/satellite_image.png")

if image is None:
    raise FileNotFoundError("Image not found!")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 2. Resize for faster processing
scale = 0.25
small = cv2.resize(
    image_rgb,
    None,
    fx=scale,
    fy=scale,
    interpolation=cv2.INTER_AREA
)

height, width, _ = small.shape

# 3. Convert RGB to Lab
lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
lab = lab.astype(np.float32)

# 4. Create spatial coordinates
y_coords, x_coords = np.mgrid[0:height, 0:width]

x_coords = (x_coords / width) * 20
y_coords = (y_coords / height) * 20

# 5. Combine colour and spatial information
features = np.dstack((
    lab,
    x_coords,
    y_coords
))

pixels = features.reshape(-1, 5)

# 6. Compare different cluster counts
cluster_values = [3, 4, 5]

os.makedirs("outputs/segmented", exist_ok=True)

plt.figure(figsize=(15, 10))

for i, k in enumerate(cluster_values):

    print(f"Processing K = {k}...")

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=5,
        max_iter=100
    )

    labels = kmeans.fit_predict(pixels)

    # Calculate average RGB colour of each cluster
    rgb_pixels = small.reshape(-1, 3)

    cluster_colours = np.zeros((k, 3), dtype=np.uint8)

    for cluster in range(k):
        cluster_pixels = rgb_pixels[labels == cluster]
        cluster_colours[cluster] = np.mean(
            cluster_pixels, axis=0
        ).astype(np.uint8)

    segmented = cluster_colours[labels]
    segmented = segmented.reshape(height, width, 3)

    # Save segmentation result
    output_path = f"outputs/segmented/kmeans_spatial_k{k}.png"
    cv2.imwrite(
        output_path,
        cv2.cvtColor(segmented, cv2.COLOR_RGB2BGR)
    )

    print(f"Saved: {output_path}")

    # Display result
    plt.subplot(2, 2, i + 1)
    plt.imshow(segmented)
    plt.title(f"Spatial K-means (K={k})")
    plt.axis("off")

# Display original image
plt.subplot(2, 2, 4)
plt.imshow(small)
plt.title("Original Image")
plt.axis("off")

plt.tight_layout()
plt.show()
