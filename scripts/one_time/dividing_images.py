import os
import pandas as pd
import shutil

def separate_images_by_health_status(csv_path, source_dir, target_dir):
    df = pd.read_csv(csv_path)

    diseased_dir = os.path.join(target_dir, 'DISEASED')
    normal_dir = os.path.join(target_dir, 'NORMAL')
    os.makedirs(diseased_dir, exist_ok=True)
    os.makedirs(normal_dir, exist_ok=True)

    for _, row in df.iterrows():
        filename = row['Image Index']
        labels = str(row['Finding Labels']).split('|')  
        src_path = os.path.join(source_dir, filename)

        if not os.path.exists(src_path):
            print(f"File not found: {filename}")
            continue

        if labels == ['No Finding']:
            dst_path = os.path.join(normal_dir, filename)
        else:
            dst_path = os.path.join(diseased_dir, filename)
        shutil.copy(src_path, dst_path)

    print("Images categorized into DISEASED and NORMAL.")


separate_images_by_health_status(
    csv_path='data/filtered_data/filtered_labels.csv',
    source_dir='data/filtered_data/filtered_images',
    target_dir='data/divided_data'
)
