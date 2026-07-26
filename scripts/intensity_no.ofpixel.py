import cv2
import matplotlib.pyplot as plt
import numpy as np
image_paths = [
    'data/filtered_data/filtered_images/00000001_000.png',
    'data/filtered_data/filtered_images/00000002_000.png',
    'data/filtered_data/filtered_images/00000003_000.png'
]

fig, axes = plt.subplots(2, 3, figsize=(15, 6))

for i, image_path in enumerate(image_paths):

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  
    axes[0, i].imshow(img, cmap='gray')
    axes[0, i].set_title(f'Image {i+1}')
    axes[0, i].axis('off')
    
    
    pixels = img.flatten()
    axes[1, i].hist(pixels, bins=256, range=(0, 255), color='gray')
    axes[1, i].set_title('Pixel Intensity')
    axes[1, i].set_xlabel('Intensity')
    axes[1, i].set_ylabel('Pixel Count')

plt.tight_layout()
plt.savefig("plots/xray_histograms.png")
plt.show()
