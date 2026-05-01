import os
import sys
import ssl

# Fix for macOS MPS (Metal Performance Shaders) missing CTC loss support
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# Fix for macOS SSL Certificate validation errors
ssl._create_default_https_context = ssl._create_unverified_context

import torch
import torch.nn as nn
import torch.optim as optim

# Add src to path
sys.path.append(os.path.join(os.getcwd(), 'src'))

from src.data_parser import DataParser
from src.data_preprocessing import DataHandler, ctc_collate_fn
from src.train import train_epoch, validate, encode_label
from src.models.anpr_model import HybridANPRModel, NUM_CLASSES
from tools.download_dataset import download_data

def main():
    # 1. Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 2. Dataset Setup (Using user's provided folder)
    data_dir = "/Users/ash8000/Downloads/archive (3)"
    
    # We use a dummy processed dir since we aren't moving files
    parser = DataParser("", "")
    raw_labels = parser.extract_from_recursive_xml(data_dir)
    
    if not raw_labels:
        print(f"No labeled data found in {data_dir}. Please verify the folder contents.")
        return

    # Filter/Limit for quick demo if needed
    # raw_labels = raw_labels[:1000] 

    image_paths = [item['image_path'] for item in raw_labels]
    encoded_labels = [encode_label(item['label']) for item in raw_labels]

    # 3. Data Loaders
    handler = DataHandler(img_size=(64, 256), batch_size=32)
    train_loader, val_loader, test_loader = handler.prepare_data_loaders(
        image_paths, 
        encoded_labels, 
        collate_fn=ctc_collate_fn
    )

    # 4. Model, Loss, Optimizer
    model = HybridANPRModel(num_classes=NUM_CLASSES)
    model.to(device)

    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    # 5. Training Loop
    epochs = 10
    best_val_acc = 0.0
    weight_path = "src/models/anpr_weights.pth"

    print(f"Starting training for {epochs} epochs...")
    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, char_acc, plate_acc = validate(model, val_loader, criterion, device)
        
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"Char Acc: {char_acc:.4f} | Plate Acc: {plate_acc:.4f}")
        
        # Save best model
        if plate_acc > best_val_acc:
            best_val_acc = plate_acc
            torch.save(model.state_dict(), weight_path)
            print(f"--> Saved best model to {weight_path}")

    print("Training Complete!")

if __name__ == "__main__":
    main()
