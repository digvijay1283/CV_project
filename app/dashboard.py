import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os
import sys

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.inference import ANPRPipeline
from src.cv_preprocessing import CVPreprocessor

st.set_page_config(page_title="Intelligent ANPR System", layout="wide")

st.title("🚗 Intelligent Number Plate Recognition System")
st.markdown("""
This dashboard demonstrates the end-to-end ANPR pipeline merging **Classical CV** and **Transformer-based Recognition**.
""")

@st.cache_resource
def load_pipeline():
    # Load the model with the weights we just trained
    weights_path = 'src/models/anpr_weights.pth'
    if not os.path.exists(weights_path):
        weights_path = None # Fallback to untrained if file missing
        
    return ANPRPipeline(model_path=weights_path, device='cpu'), CVPreprocessor()

pipeline, preprocessor = load_pipeline()

col1, col2 = st.columns([1, 1])

with col1:
    st.header("📤 Upload Vehicle Image")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, 1)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        st.image(image_rgb, caption="Original Image", use_container_width=True)
        
        if st.button("🚀 Process Image"):
            with st.spinner("Analyzing..."):
                # Run full inference
                # Save temp file for the pipeline to consume
                temp_path = "temp_input.jpg"
                cv2.imwrite(temp_path, image)
                
                result = pipeline.process_image(temp_path)
                
                if "error" in result:
                    st.error(f"Detection failed: {result['error']}")
                else:
                    st.session_state['inference_result'] = result
                    st.session_state['raw_image'] = image
                
                if os.path.exists(temp_path):
                    os.remove(temp_path)

with col2:
    if 'inference_result' in st.session_state:
        result = st.session_state['inference_result']
        raw_image = st.session_state['raw_image']
        
        st.header("📊 Recognition Results")
        
        # Display Decoded Plate
        st.success(f"### Detected Plate: **{result['plate_text']}**")
        
        st.info(f"**Analytics Status:** {result['analytics']['message']}")
        st.write(f"**Timestamp:** {result['timestamp']}")
        
        st.divider()
        st.header("🔍 Pipeline Visualization")
        
        tabs = st.tabs(["Localization", "Preprocessing", "Analytics"])
        
        with tabs[0]:
            st.subheader("Plate Localization")
            # Draw box on original
            box = np.array(result['plate_coordinates'], dtype=np.int32)
            viz_img = raw_image.copy()
            cv2.polylines(viz_img, [box], True, (0, 255, 0), 3)
            st.image(cv2.cvtColor(viz_img, cv2.COLOR_BGR2RGB), caption="Region of Interest", use_container_width=True)
            
        with tabs[1]:
            st.subheader("Traditional CV Steps")
            # Show thresholding and edge detection for transparency
            thresh = preprocessor.apply_thresholding(raw_image)
            st.image(thresh, caption="Segmented Mask (Thresholding)", use_container_width=True)
            
            # Corner detection visualization
            corners = preprocessor.extract_corners(raw_image)
            corner_img = raw_image.copy()
            for corner in corners:
                cv2.circle(corner_img, (int(corner[0]), int(corner[1])), 5, (0, 0, 255), -1)
            st.image(cv2.cvtColor(corner_img, cv2.COLOR_BGR2RGB), caption="Harris Corners Detected", use_container_width=True)

        with tabs[2]:
            st.subheader("Parking Management")
            st.metric(label="Parking Occupancy (Zone A)", value=result['analytics'].get('occupancy', 'N/A'))
            st.json(result['analytics'])
    else:
        st.info("Upload an image and click Process to see results.")

st.sidebar.markdown("### System Configuration")
st.sidebar.write("**Backbone:** CNN (ResNet18)")
st.sidebar.write("**Sequence Decoder:** Transformer")
st.sidebar.write("**Device:** CPU")
