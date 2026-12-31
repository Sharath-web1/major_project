import os
from PIL import Image

def clean_and_verify_yolo_dataset(dataset_dir):
    supported_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    splits = ['train', 'valid', 'val', 'test']
    
    total_images_scanned = 0
    corrupted_images_removed = 0
    orphaned_files_removed = 0
    images_converted_to_rgb = 0

    print("🔍 Starting Dataset Cleaning Process...\n")

    for split in splits:
        split_path = os.path.join(dataset_dir, split)
        img_dir = os.path.join(split_path, 'images')
        label_dir = os.path.join(split_path, 'labels')

        if not os.path.exists(img_dir):
            continue

        print(f"--- Processing split: [{split}] ---")

        for img_name in os.listdir(img_dir):
            img_path = os.path.join(img_dir, img_name)
            
            if not os.path.isfile(img_path):
                continue

            total_images_scanned += 1
            file_stem = os.path.splitext(img_name)[0]
            label_path = os.path.join(label_dir, f"{file_stem}.txt")

            if not img_name.lower().endswith(supported_extensions):
                os.remove(img_path)
                if os.path.exists(label_path):
                    os.remove(label_path)
                corrupted_images_removed += 1
                continue

            is_valid = True
            try:
                with Image.open(img_path) as img:
                    img.verify()
                
                with Image.open(img_path) as img:
                    if img.mode != 'RGB':
                        img.convert('RGB').save(img_path)
                        images_converted_to_rgb += 1

            except Exception as e:
                if os.path.exists(img_path):
                    os.remove(img_path)
                if os.path.exists(label_path):
                    os.remove(label_path)
                corrupted_images_removed += 1
                is_valid = False

            if not is_valid:
                continue

            if not os.path.exists(label_path) or os.path.getsize(label_path) == 0:
                os.remove(img_path)
                if os.path.exists(label_path):
                    os.remove(label_path)
                orphaned_files_removed += 1

    print("\n" + "="*50)
    print("✅ DATA CLEANING COMPLETE SUMMARY")
    print("="*50)
    print(f"Total Images Scanned:        {total_images_scanned}")
    print(f"Corrupted Images Removed:    {corrupted_images_removed}")
    print(f"Orphaned/Unlabeled Removed:  {orphaned_files_removed}")
    print(f"Images Converted to RGB:     {images_converted_to_rgb}")
    print("="*50)

clean_and_verify_yolo_dataset('dataset')