import cv2
import matplotlib.pyplot as plt
import numpy as np
from train_model import preprocess_img
image_paths = [
    'data/filtered_data/filtered_images/00000001_000.png',
    'data/filtered_data/filtered_images/00000002_000.png',
    'data/filtered_data/filtered_images/00000003_000.png'
]

fig, axes = plt.subplots(2, 3, figsize=(15, 6))

for i, image_path in enumerate(image_paths):

    img = preprocess_img(image_path, to_rgb=False)  
    axes[0, i].imshow(img, cmap='gray')
    axes[0, i].set_title(f'Image {i+1}')
    axes[0, i].axis('off')
    
    
    pixels = (img.flatten() * 255).astype(np.uint8)
    axes[1, i].hist(pixels, bins=256, range=(0, 255), color='gray')
    axes[1, i].set_title('Pixel Intensity')
    axes[1, i].set_xlabel('Intensity')
    axes[1, i].set_ylabel('Pixel Count')

plt.tight_layout()
plt.savefig("plots/preprocessed_histograms.png")
plt.show()

