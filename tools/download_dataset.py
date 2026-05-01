import kagglehub
import os
import shutil
import ssl

# Fix for macOS SSL Certificate validation errors
ssl._create_default_https_context = ssl._create_unverified_context

def download_data():
    print("Downloading high-quality OCR dataset from Kaggle...")
    # This dataset contains 30k+ images with filenames as labels
    # Use the most popular Indian license plate OCR dataset slug
    path = kagglehub.dataset_download("sachinpatel21/indian-license-plate-dataset")
    
    dest_path = "./data/ocr_dataset"
    os.makedirs(dest_path, exist_ok=True)
    
    # Check if dataset is nested
    source_dir = path
    # Some kagglehub downloads have a nested folder
    items = os.listdir(path)
    if len(items) == 1 and os.path.isdir(os.path.join(path, items[0])):
        source_dir = os.path.join(path, items[0])
        
    print(f"Dataset downloaded to: {source_dir}")
    print(f"Moving dataset to {dest_path}...")
    
    # We only need the images folder for recognition training
    # Many datasets have 'images' or just files at root
    for item in os.listdir(source_dir):
        s = os.path.join(source_dir, item)
        d = os.path.join(dest_path, item)
        if os.path.isdir(s):
            if os.path.exists(d):
                shutil.rmtree(d)
            shutil.copytree(s, d)
        else:
            shutil.copy2(s, d)
            
    print("Dataset setup complete.")
    return dest_path

if __name__ == "__main__":
    download_data()
