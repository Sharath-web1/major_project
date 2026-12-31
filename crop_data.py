import os
import cv2

def prepare_classification_dataset(src_dataset_dir, output_dir):
    """
    Reads YOLO bounding box files, crops defect regions,
    and organizes them into class folders for CNN/VGG models.
    """
    splits = ['train', 'valid', 'val', 'test']
    total_crops = 0

    print("✂️ Starting Auto-Cropping of Defect Bounding Boxes...\n")

    for split in splits:
        split_path = os.path.join(src_dataset_dir, split)
        img_dir = os.path.join(split_path, 'images')
        label_dir = os.path.join(split_path, 'labels')

        if not os.path.exists(img_dir):
            continue

        print(f"--- Processing split: [{split}] ---")

        for img_name in os.listdir(img_dir):
            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
                continue

            img_path = os.path.join(img_dir, img_name)
            file_stem = os.path.splitext(img_name)[0]
            label_path = os.path.join(label_dir, f"{file_stem}.txt")

            if not os.path.exists(label_path):
                continue

            image = cv2.imread(img_path)
            if image is None:
                continue

            h, w, _ = image.shape

            with open(label_path, 'r') as f:
                lines = f.readlines()

            for idx, line in enumerate(lines):
                parts = line.strip().split()
                if len(parts) < 5:
                    continue

                class_id = parts[0]

                # Convert YOLO normalized coordinates to bounding box pixels
                x_center, y_center, bw, bh = map(float, parts[1:5])
                xmin = max(0, int((x_center - bw / 2) * w))
                ymin = max(0, int((y_center - bh / 2) * h))
                xmax = min(w, int((x_center + bw / 2) * w))
                ymax = min(h, int((y_center + bh / 2) * h))

                # Crop bounding box region
                crop = image[ymin:ymax, xmin:xmax]
                if crop.size == 0:
                    continue

                # Store in standard train/val folders
                target_split = 'val' if split in ['valid', 'val'] else split
                save_dir = os.path.join(output_dir, target_split, f"class_{class_id}")
                os.makedirs(save_dir, exist_ok=True)

                crop_name = f"{file_stem}_crop{idx}.jpg"
                cv2.imwrite(os.path.join(save_dir, crop_name), crop)
                total_crops += 1

    print("\n" + "="*50)
    print("✅ AUTO-CROPPING COMPLETE SUMMARY")
    print("="*50)
    print(f"Total Cropped Defect Patches Saved: {total_crops}")
    print(f"Output Directory:                   '{output_dir}'")
    print("="*50)

prepare_classification_dataset('dataset', 'ds1_cropped')