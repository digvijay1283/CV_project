import torch
import torch.nn as nn
import torchvision.models as models

# Character Mapping Constants
CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHAR_TO_IDX = {char: idx + 1 for idx, char in enumerate(CHARSET)}  # 0 is reserved for CTC blank
IDX_TO_CHAR = {idx: char for char, idx in CHAR_TO_IDX.items()}
NUM_CLASSES = len(CHARSET) + 1 # +1 for CTC blank token

class CNNBackbone(nn.Module):
    def __init__(self, cnn_type='resnet18'):
        super().__init__()
        if cnn_type == 'resnet18':
            resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            # Remove the fully connected layer and avgpool
            self.feature_extractor = nn.Sequential(*list(resnet.children())[:-2])
            self.out_channels = 512
        else:
            raise NotImplementedError("Only ResNet18 is implemented for simplicity.")

    def forward(self, x):
        # x: (B, C, H, W) -> output: (B, C', H', W')
        features = self.feature_extractor(x)
        return features

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x is (seq_len, batch_size, d_model)
        x = x + self.pe[:x.size(0), :]
        return x

class HybridANPRModel(nn.Module):
    def __init__(self, num_classes, hidden_size=256, n_heads=8, num_encoder_layers=3):
        super().__init__()
        self.backbone = CNNBackbone('resnet18')
        
        # After resnet18, features are (B, 512, H', W')
        # We need to pool or reshape dimension H' and W' to form a sequence width-wise
        # e.g., if input is H=224, W=224, feature map is B x 512 x 7 x 7.
        # For OCR/ANPR, typical inputs are e.g., 64x256 -> B x 512 x 2 x 8
        # We'll adaptively pool height to 1.
        self.avg_pool = nn.AdaptiveAvgPool2d((1, None))
        
        # Project 512 channels to hidden_size
        self.linear_proj = nn.Linear(self.backbone.out_channels, hidden_size)
        
        # Transformer setup
        self.pos_encoder = PositionalEncoding(hidden_size)
        encoder_layers = nn.TransformerEncoderLayer(d_model=hidden_size, nhead=n_heads, dim_feedforward=512)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_encoder_layers)
        
        # Final classification head
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # 1. Feature Extraction
        cnn_features = self.backbone(x)  # (B, 512, H', W')
        
        # 2. Prepare sequence for Transformer
        # We pool the height dimension to 1 to get a 1D sequence of features
        pooled_features = self.avg_pool(cnn_features)  # (B, 512, 1, W')
        
        # Squeeze height and permute to (Seq_len, Batch, Features) for standard PyTorch transformer
        pooled_features = pooled_features.squeeze(2)  # (B, 512, W')
        seq_features = pooled_features.permute(2, 0, 1) # (W', B, 512)
        
        # Project to hidden size
        seq_features = self.linear_proj(seq_features) # (W', B, hidden_size)
        
        # 3. Transformer Sequence Modeling
        seq_features = self.pos_encoder(seq_features)
        transformer_out = self.transformer_encoder(seq_features) # (W', B, hidden_size)
        
        # 4. Final Classification Head
        logits = self.fc(transformer_out) # (W', B, num_classes)
        return logits
