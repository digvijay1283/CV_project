import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import albumentations as A
from albumentations.pytorch import ToTensorV2
import ssl

# Fix for macOS SSL Certificate validation errors
ssl._create_default_https_context = ssl._create_unverified_context

class ANPRDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
        
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path)
        if image is not None:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            # Fallback for broken images
            image = np.zeros((224, 224, 3), dtype=np.uint8)
            
        label = self.labels[idx]
        
        # If label is a string, we might need to encode it here if not already done
        # but better to pass encoded lists to the class.
        
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
            
        return image, torch.tensor(label, dtype=torch.long), len(label)

def ctc_collate_fn(batch):
    """
    Custom collation to handle variable length labels for CTC loss.
    """
    images, labels, label_lengths = zip(*batch)
    images = torch.stack(images, 0)
    
    # Flatten labels for CTCLoss (expects a flat 1D tensor)
    flat_labels = torch.cat(labels)
    label_lengths = torch.tensor(label_lengths, dtype=torch.long)
    
    return images, flat_labels, label_lengths

# Simple wrapper for Subset with transforms
class TransformedSubset(Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform
    def __len__(self):
        return len(self.subset)
    def __getitem__(self, idx):
        x, label, length = self.subset[idx]
        if self.transform:
             augmented = self.transform(image=x)
             x = augmented['image']
        return x, label, length

class DataHandler:
    def __init__(self, img_size=(224, 224), batch_size=32):
        self.img_size = img_size
        self.batch_size = batch_size
        
        # Define Training Augmentations
        self.train_transform = A.Compose([
            A.Resize(height=self.img_size[0], width=self.img_size[1]),
            A.Rotate(limit=15, p=0.5),
            A.RandomBrightnessContrast(p=0.5),
            A.GaussianBlur(blur_limit=(3, 7), p=0.3),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
        
        # Define Validation/Test Augmentations (Only Resize and Normalize)
        self.val_transform = A.Compose([
            A.Resize(height=self.img_size[0], width=self.img_size[1]),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])

    def prepare_data_loaders(self, image_paths: list, labels: list, collate_fn=None):
        """
        Splits data 70/15/15 and returns train, val, and test dataloaders
        """
        full_dataset = ANPRDataset(image_paths, labels, transform=None)
        
        total_size = len(full_dataset)
        train_size = int(0.7 * total_size)
        val_size = int(0.15 * total_size)
        test_size = total_size - train_size - val_size
        
        train_ds, val_ds, test_ds = random_split(
            full_dataset, 
            [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        # Re-initialize subsets
        train_dataset = TransformedSubset(train_ds, self.train_transform)
        val_dataset = TransformedSubset(val_ds, self.val_transform)
        test_dataset = TransformedSubset(test_ds, self.val_transform)
        
        # Create DataLoaders
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=2, collate_fn=collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=2, collate_fn=collate_fn)
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=2, collate_fn=collate_fn)
        
        return train_loader, val_loader, test_loader
