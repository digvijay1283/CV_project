import os
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import logging
from src.inference import ANPRPipeline

# Setup basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ANPR Engine API",
    description="Intelligent Number Plate Recognition System API",
    version="1.0.0"
)

# Initialize pipeline (loads model architecture; expects weights to be trained)
try:
    pipeline = ANPRPipeline(device='cpu')
except Exception as e:
    logger.error(f"Failed to initialize pipeline: {e}")
    # Still allow app to start, but requests will fail if pipeline isn't ready
    pipeline = None

@app.get("/")
def health_check():
    """Basic health check endpoint"""
    return {"status": "ok", "message": "ANPR API is running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...), zone: str = "ZONE_A"):
    """
    Endpoint for uploading a vehicle image and returning the decoded license plate 
    and parking analytics insights.
    """
    if pipeline is None:
        raise HTTPException(status_code=500, detail="ANPR Pipeline is not initialized properly")
        
    if not file.content_type.startswith("image/"):
         raise HTTPException(status_code=400, detail="File provided is not an image.")
         
    try:
         contents = await file.read()
         nparr = np.frombuffer(contents, np.uint8)
         img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
         
         if img is None:
              raise HTTPException(status_code=400, detail="Could not decode image.")
              
         # Save temporary file for inference (or modify inference pipeline to take memory bytes)
         temp_path = f"/tmp/{file.filename}"
         cv2.imwrite(temp_path, img)
         
         # Run inference
         result = pipeline.process_image(temp_path, zone=zone)
         
         # Clean up
         if os.path.exists(temp_path):
             os.remove(temp_path)
             
         return JSONResponse(content=result)
         
    except Exception as e:
         logger.error(f"Error processing image: {e}")
         raise HTTPException(status_code=500, detail=str(e))
