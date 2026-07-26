import os
import shutil
import pandas as pd

csv_path = "data/raw_data/Data_Entry_2017_v2020.csv"  
images_dir = "data/raw_data/images"   
output_dir = "data/filtered_data/filtered_images"  
output_csv = "data/filtered_data/filtered_labels.csv"  

df = pd.read_csv(csv_path)
df_filtered = df.head(63)
os.makedirs(output_dir, exist_ok=True)
for filename in df_filtered['Image Index']:
    src_path = os.path.join(images_dir, filename)
    dst_path = os.path.join(output_dir, filename)
    if os.path.exists(src_path):
        shutil.copy(src_path, dst_path)
    else:
        print(f"Warning: {filename} not found in {images_dir}")

df_filtered.to_csv(output_csv, index=False)
print("First 63 images and CSV entries have been saved.")