import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from models.anpr_model import HybridANPRModel, CHARSET, CHAR_TO_IDX, IDX_TO_CHAR, NUM_CLASSES
from data_preprocessing import DataHandler
from data_parser import DataParser

def encode_label(label_text):
    return [CHAR_TO_IDX[c] for c in label_text if c in CHAR_TO_IDX]

def calculate_accuracy(preds, labels, preds_lengths, labels_lengths):
    # Decode preds (greedy CTC decoding)
    _, max_indices = torch.max(preds, dim=2)
    max_indices = max_indices.transpose(0, 1) # (B, Seq_len)
    
    char_acc = 0
    plate_acc = 0
    total_chars = 0
    batch_size = max_indices.size(0)
    
    for i in range(batch_size):
        pred_seq = max_indices[i][:preds_lengths[i]]
        
        decoded_pred = []
        prev_char = -1
        for char in pred_seq.tolist():
            if char != 0 and char != prev_char:
                decoded_pred.append(char)
            prev_char = char
            
        # Target sequence from flat labels
        start_idx = int(torch.sum(labels_lengths[:i])) if i > 0 else 0
        label_seq = labels[start_idx : start_idx + labels_lengths[i]].tolist()
        
        # Compare decoded sequences
        if decoded_pred == label_seq:
            plate_acc += 1
            
        # Character level matches
        min_len = min(len(decoded_pred), len(label_seq))
        matches = sum(1 for p, l in zip(decoded_pred[:min_len], label_seq[:min_len]) if p == l)
        char_acc += matches
        total_chars += len(label_seq)
        
    return char_acc, plate_acc, total_chars, batch_size

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    
    for images, labels, label_lengths in dataloader:
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        
        # Model predictions (Seq_len, Batch, Num_classes)
        preds = model(images)
        preds_lengths = torch.full(size=(images.size(0),), fill_value=preds.size(0), dtype=torch.long)
        
        # Calculate CTC Loss
        # Log_softmax is required before CTC Loss
        log_preds = nn.functional.log_softmax(preds, dim=2)
        loss = criterion(log_preds, labels, preds_lengths, label_lengths)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    return total_loss / len(dataloader)


def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    total_char_acc = 0
    total_plate_acc = 0
    total_chars = 0
    total_plates = 0
    
    with torch.no_grad():
        for images, labels, label_lengths in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            
            preds = model(images)
            preds_lengths = torch.full(size=(images.size(0),), fill_value=preds.size(0), dtype=torch.long)
            
            log_preds = nn.functional.log_softmax(preds, dim=2)
            loss = criterion(log_preds, labels, preds_lengths, label_lengths)
            
            total_loss += loss.item()
            
            char_acc, plate_acc, t_chars, b_size = calculate_accuracy(preds, labels, preds_lengths, label_lengths)
            total_char_acc += char_acc
            total_plate_acc += plate_acc
            total_chars += t_chars
            total_plates += b_size
            
    avg_loss = total_loss / len(dataloader)
    char_accuracy = total_char_acc / total_chars if total_chars > 0 else 0
    plate_accuracy = total_plate_acc / total_plates if total_plates > 0 else 0
    
    return avg_loss, char_accuracy, plate_accuracy

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = HybridANPRModel(num_classes=NUM_CLASSES)
    model.to(device)
    
    # Needs blank=0 mapping
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    
    # Placeholder for dataloader to demonstrate code logic without full data logic
    # train_loader, val_loader = get_dataloaders(...)
    # 
    # for epoch in range(10):
    #     train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
    #     val_loss, c_acc, p_acc = validate(model, val_loader, criterion, device)
    #     print(f"Epoch {epoch}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Plate Acc: {p_acc:.4f}")
    
    print("Training setup created.")
