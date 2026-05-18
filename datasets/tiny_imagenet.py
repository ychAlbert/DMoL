import os
import requests
import zipfile
from tqdm import tqdm
from torch.utils.data import Dataset
from PIL import Image

class TinyImageNetDataset(Dataset):
    def __init__(self, root, train=True, transform=None):
        self.root_dir = root
        self.train = train
        self.transform = transform
        self.data_dir = os.path.join(self.root_dir, 'tiny-imagenet-200')
        
        self.class_to_idx = {}
        self.idx_to_class = {}
        self.images = []

        with open(os.path.join(self.data_dir, 'wnids.txt'), 'r') as f:
            for i, line in enumerate(f):
                class_id = line.strip()
                self.class_to_idx[class_id] = i
                self.idx_to_class[i] = class_id
        
        if self.train:
            train_data_dir = os.path.join(self.data_dir, 'train')
            for class_id in os.listdir(train_data_dir):
                if class_id not in self.class_to_idx:
                    continue
                class_idx = self.class_to_idx[class_id]
                image_dir = os.path.join(train_data_dir, class_id, 'images')
                for img_name in os.listdir(image_dir):
                    if img_name.endswith('.JPEG'):
                        self.images.append((os.path.join(image_dir, img_name), class_idx))
        else:
            val_annotations_path = os.path.join(self.data_dir, 'val', 'val_annotations.txt')
            with open(val_annotations_path, 'r') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    img_name, class_id = parts[0], parts[1]
                    if class_id in self.class_to_idx:
                        class_idx = self.class_to_idx[class_id]
                        img_path = os.path.join(self.data_dir, 'val', 'images', img_name)
                        self.images.append((img_path, class_idx))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path, label = self.images[idx]
        with open(img_path, 'rb') as f:
            image = Image.open(f).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

def download_and_unzip(url, root_dir):
    os.makedirs(root_dir, exist_ok=True)
    zip_path = os.path.join(root_dir, 'tiny-imagenet-200.zip')
    dataset_path = os.path.join(root_dir, 'tiny-imagenet-200')

    if os.path.exists(dataset_path):
        print("Tiny ImageNet dataset already exists.")
        return

    print(f"Downloading Tiny ImageNet from {url}...")
    try:
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            total_size = int(r.headers.get('content-length', 0))
            with open(zip_path, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True, unit_divisor=1024, desc="Downloading") as pbar:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)
                        pbar.update(len(chunk))
    except Exception as e:
        print(f"Error downloading the file: {e}")
        if os.path.exists(zip_path): os.remove(zip_path)
        return

    print("Unzipping dataset...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(root_dir)
    
    os.remove(zip_path)
    print("Dataset ready.")
