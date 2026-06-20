import os
import glob
import shutil

print("Setting up visdrone_images directory...")

# Source directory of VisDrone validation images. Override with the VISDRONE_SRC
# environment variable; defaults to the Ultralytics dataset cache layout.
src_dir = os.environ.get(
    "VISDRONE_SRC",
    os.path.join(os.path.expanduser("~"), "datasets", "VisDrone", "images", "val"),
)

if not os.path.exists(src_dir):
    print(f"ERROR: VisDrone validation images not found at {src_dir}.")
    print("Wait for train_visdrone.py to finish downloading and extracting the dataset.")
    exit(1)

dest_dir = 'visdrone_images'
os.makedirs(dest_dir, exist_ok=True)

images = sorted(glob.glob(os.path.join(src_dir, '*.jpg')))
if not images:
    print(f"ERROR: No JPG images found in {src_dir}")
    exit(1)

num_copied = 0
for i, img_path in enumerate(images):
    dest_path = os.path.join(dest_dir, os.path.basename(img_path))
    if not os.path.exists(dest_path):
        shutil.copy2(img_path, dest_path)
    num_copied += 1

print(f"Successfully ensured {num_copied} VisDrone validation images are in {dest_dir}/")
