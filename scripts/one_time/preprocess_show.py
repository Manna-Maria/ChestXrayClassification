import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from train_model import preprocess_img
import matplotlib.pyplot as plt
image_path = 'data/filtered_data/filtered_images/00000001_000.png'
img = preprocess_img(image_path, to_rgb=False)  
plt.imshow(img, cmap='gray')     
plt.axis('off')
plt.savefig("preprocessed_img.png", bbox_inches='tight', pad_inches=0)
plt.show()