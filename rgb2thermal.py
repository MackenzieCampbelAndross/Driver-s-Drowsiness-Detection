import cv2
import os

input_dir = "/content/dataset/train"
output_dir = "/content/train_thermal"

os.makedirs(output_dir, exist_ok=True)

for category in ["drowsy", "non_drowsy"]:
    os.makedirs(os.path.join(output_dir, category), exist_ok=True)
    count = 0
    for img_name in os.listdir(os.path.join(input_dir, category)):
        if count >= 50:
            break
        img_path = os.path.join(input_dir, category, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_thermal = cv2.applyColorMap(img_gray, cv2.COLORMAP_JET)
        cv2.imwrite(os.path.join(output_dir, category, img_name), img_thermal)  
        count += 1
        if count % 10 == 0:
            print(f"Processed {count} images in category {category}", flush=True)
