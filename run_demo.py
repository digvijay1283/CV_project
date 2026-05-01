import cv2
import numpy as np
import os
import torch
import ssl

# Bypass SSL verification for model downloads (common issue on macOS)
ssl._create_default_https_context = ssl._create_unverified_context

from src.inference import ANPRPipeline

def create_dummy_vehicle_image(output_path="docs/dummy_car.jpg"):
    """
    Creates a simple dummy image of a car with a license plate for demonstration.
    """
    # Create a 600x800 background (dark grey car surface)
    img = np.full((600, 800, 3), (40, 40, 40), dtype=np.uint8)
    
    # Draw a white rectangle for the plate
    # Plate coordinates: (x1, y1) to (x2, y2)
    x1, y1, x2, y2 = 300, 400, 550, 480
    cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 2) # Border
    
    # Add dummy text to signify a plate
    # In a real scenario, our model would read this after preprocessing
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, "MH12AB1234", (x1 + 20, y1 + 55), font, 1.2, (0, 0, 0), 3)
    
    # Save the dummy image
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, img)
    return output_path

def main():
    print("--- ANPR System Demo ---")
    
    # 1. Create a dummy image for testing
    img_path = create_dummy_vehicle_image()
    print(f"[1] Created dummy test image at: {img_path}")
    
    # 2. Initialize the pipeline
    # Note: Using CPU for simplicity in this demo.
    print("[2] Initializing ANPR Pipeline (Loading CNN + Transformer)...")
    pipeline = ANPRPipeline(device='cpu')
    
    # 3. Run Inference
    print("[3] Running Inference...")
    result = pipeline.process_image(img_path, zone="ZONE_A")
    
    # 4. Display Results
    print("\n--- RESULTS ---")
    if "error" in result:
        print(f"Error: {result['error']}")
    else:
        print(f"Detected Plate: {result['plate_text']}")
        print(f"Plate Location: {result['plate_coordinates']}")
        print(f"Analytics Status: {result['analytics']['status']}")
        print(f"Analytics Message: {result['analytics']['message']}")
        print(f"Timestamp: {result['timestamp']}")
    print("----------------")

if __name__ == "__main__":
    main()
