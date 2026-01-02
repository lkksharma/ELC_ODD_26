
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
import tempfile
import os

# --- Configuration ---
CLASS_NAMES = ['cloudy', 'foggy', 'rainy', 'snowy', 'sunny']
RELIABLE_CLASSES = ['sunny', 'cloudy']
UNRELIABLE_CLASSES = ['foggy', 'rainy', 'snowy']

# Check for MPS
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# --- Model Loading ---
@st.cache_resource
def load_model():
    model = models.mobilenet_v2(pretrained=False) # We load weights, so pretrained=False structure
    # Recreate the head
    num_ftrs = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(num_ftrs, 5) 
    )
    
    # Load weights
    try:
        model.load_state_dict(torch.load('model_weights.pth', map_location=device))
    except FileNotFoundError:
        st.error("Model weights not found! Please run the training pipeline first.")
        return None
        
    model = model.to(device)
    model.eval()
    return model

# --- Preprocessing ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# --- Inference Logic ---
def predict_image(model, image):
    img_t = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_t)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        confidence, pred_idx = torch.max(probs, 1)
        
    class_name = CLASS_NAMES[pred_idx.item()]
    conf_score = confidence.item()
    return class_name, conf_score

def get_reliability(class_name, confidence):
    if class_name in UNRELIABLE_CLASSES:
        return "UNRELIABLE", "⚠️ Vision Systems may be compromised."
    elif confidence < 0.6: # Low confidence threshold
        return "UNCERTAIN", "❓ Low confidence prediction."
    else:
        return "RELIABLE", "✅ Scene is clear/safe for vision."

# --- UI ---
st.set_page_config(page_title="Scene Reliability Estimator", layout="wide")

st.title("Fog Detection & Scene Reliability")
st.markdown("""
**Objective:** Determine if a visual scene is reliable for downstream autonomous tasks.
""")

model = load_model()

tab1, tab2 = st.tabs(["🖼️ Image Inference", "🎥 Video Inference"])

# --- Tab 1: Image ---
with tab1:
    uploaded_file = st.file_uploader("Upload an Image", type=['jpg', 'jpeg', 'png'])
    
    if uploaded_file and model:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption='Uploaded Image', use_column_width=True)
        
        with st.spinner('Analyzing...'):
            class_name, conf = predict_image(model, image)
            status, msg = get_reliability(class_name, conf)
            
        # Display
        col1, col2, col3 = st.columns(3)
        col1.metric("Weather Class", class_name.title())
        col2.metric("Confidence", f"{conf:.2%}")
        col3.metric("System Status", status)
        
        if status == "UNRELIABLE":
            st.error(msg)
        elif status == "UNCERTAIN":
            st.warning(msg)
        else:
            st.success(msg)

# --- Tab 2: Video ---
with tab2:
    uploaded_video = st.file_uploader("Upload a Video", type=['mp4', 'mov', 'avi'])
    
    if uploaded_video and model:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())
        video_path = tfile.name
        
        st.video(video_path)
        
        if st.button("Analyze Video"):
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Extract 4 equidistant frames
            frame_indices = np.linspace(0, total_frames-1, 4, dtype=int)
            predictions = []
            confidences = []
            frames_shown = []
            
            progress_bar = st.progress(0)
            
            for i, idx in enumerate(frame_indices):
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(frame_rgb)
                    
                    c_name, conf = predict_image(model, pil_img)
                    predictions.append(c_name)
                    confidences.append(conf)
                    frames_shown.append(pil_img)
                    
                progress_bar.progress((i+1)/4)
                
            cap.release()
            os.unlink(video_path)
            
            # Hard Voting
            vote_counts = Counter(predictions)
            final_class, count = vote_counts.most_common(1)[0]
            avg_conf = np.mean(confidences)
            
            st.write("---")
            st.subheader("Frame Analysis")
            cols = st.columns(4)
            for i, (img, pred, conf) in enumerate(zip(frames_shown, predictions, confidences)):
                with cols[i]:
                    st.image(img, use_column_width=True)
                    st.caption(f"{pred} ({conf:.1%})")
            
            st.write("---")
            st.subheader("Final Verdict")
            
            status, msg = get_reliability(final_class, avg_conf)
            
            c1, c2 = st.columns(2)
            c1.metric("Consensus Class", final_class.title())
            c2.metric("Avg Confidence", f"{avg_conf:.2%}")
            
            if status == "UNRELIABLE":
                st.error(f"❌ {status}: {msg}")
            else:
                st.success(f"✅ {status}: {msg}")

