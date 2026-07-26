import os
from PIL import Image

def clean_icc_profiles(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for filename in os.listdir(input_dir):
        if filename.lower().endswith('.png'):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)
            with Image.open(input_path) as img:
                img.save(output_path, icc_profile=None)
                 
input_folder = "data/filtered_data/filtered_images"
output_folder = "data/cleaned_images"
clean_icc_profiles(input_folder, output_folder)