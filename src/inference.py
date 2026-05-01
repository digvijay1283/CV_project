import torch
import cv2
import numpy as np
from datetime import datetime
from src.cv_preprocessing import CVPreprocessor
from src.models.anpr_model import HybridANPRModel, NUM_CLASSES, IDX_TO_CHAR
from src.analytics import AnalyticsEngine

class ANPRPipeline:
    def __init__(self, model_path=None, device='cpu'):
        self.device = torch.device(device)
        self.preprocessor = CVPreprocessor()
        self.analytics = AnalyticsEngine()
        
        # Load Model
        self.model = HybridANPRModel(num_classes=NUM_CLASSES)
        if model_path:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

    def decode_predictions(self, preds):
        _, max_indices = torch.max(preds, dim=2)
        max_indices = max_indices.transpose(0, 1).squeeze(0) # (Seq_len)
        
        decoded_pred = []
        prev_char = -1
        for char in max_indices.tolist():
            if char != 0 and char != prev_char: # 0 is CTC blank
                decoded_pred.append(IDX_TO_CHAR[char])
            prev_char = char
            
        return "".join(decoded_pred)

    def process_image(self, image_path: str, zone: str = "ZONE_A"):
        """
        End-to-End inference on a single image.
        1. Preprocess & Localize Plate
        2. CNN + Transformer Recognition
        3. Analytics & Logging
        """
        # Load image
        img = cv2.imread(image_path)
        if img is None:
            return {"error": "Image not found"}
            
        # 1. Localize Plate
        plate_img, rect = self.preprocessor.extract_plate(img)
        
        if plate_img is None:
            return {"error": "No plate detected"}
            
        # Resize plate to expected input dimensions for the model (e.g., 64x256)
        plate_img_resized = cv2.resize(plate_img, (256, 64))
        
        # Normalize and convert to tensor
        input_tensor = torch.tensor((plate_img_resized / 255.0).transpose(2,0,1), dtype=torch.float32).unsqueeze(0)
        
        # Normalize like ImageNet
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        input_tensor = (input_tensor - mean) / std
        input_tensor = input_tensor.to(self.device)
        
        # 2. Recognition
        with torch.no_grad():
            preds = self.model(input_tensor)
            
        # Decode
        plate_text = self.decode_predictions(preds)
        
        # 3. Analytics
        now = datetime.now()
        is_duplicate = self.analytics.check_duplicate(plate_text, now)
        
        if not is_duplicate:
            entry_log = self.analytics.log_entry(plate_text, zone)
        else:
            entry_log = {"status": "SKIPPED", "message": "Duplicate detection"}
            
        return {
            "plate_text": plate_text,
            "plate_coordinates": rect.tolist() if rect is not None else None,
            "analytics": entry_log,
            "timestamp": now.isoformat()
        }
