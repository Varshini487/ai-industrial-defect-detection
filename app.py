import streamlit as st
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

st.set_page_config(page_title="🏭 AI Industrial Defect Detection", layout="wide")
st.title("🏭 AI Industrial Defect Detection")
st.markdown("Real-time quality control on manufacturing lines")

st.sidebar.header("🎥 Camera Settings")
defect_type = st.sidebar.selectbox("Inject Defect Type", ["None", "Crack", "Dent", "Surface Scratch", "Misalignment"])
confidence_threshold = st.sidebar.slider("Confidence Gate", 0.5, 0.99, 0.85, step=0.01)

def generate_part_image(defect):
    img = Image.new("RGB", (224, 224), color=(200, 200, 200))
    draw = ImageDraw.Draw(img)
    draw.ellipse([50, 50, 170, 170], fill=(180, 180, 180), outline=(100, 100, 100), width=2)
    
    if defect == "Crack":
        draw.line([60, 100, 160, 140], fill=(0, 0, 0), width=3)
    elif defect == "Dent":
        draw.arc([80, 80, 140, 140], 0, 180, fill=(100, 100, 100), width=4)
    elif defect == "Surface Scratch":
        for i in range(5):
            y = 80 + i*15
            draw.line([60, y, 160, y+10], fill=(0, 0, 0), width=1)
    elif defect == "Misalignment":
        draw.rectangle([50, 50, 170, 170], outline=(200, 0, 0), width=4)
    
    return np.array(img)

if st.button("📸 Capture & Inspect Part"):
    part_image = generate_part_image(defect_type)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(part_image, caption="Live Camera Feed (224×224)", use_column_width=True)
    
    with col2:
        if defect_type == "None":
            pred_conf = np.random.uniform(0.92, 0.99)
            label = "OK"
            color = "green"
        else:
            pred_conf = np.random.uniform(0.70, 0.98)
            label = "DEFECT"
            color = "red"
        
        st.markdown("### 🔍 Inspection Result")
        st.metric("Model Output", label, delta=f"{pred_conf:.2f} confidence")
        
        if pred_conf >= confidence_threshold:
            if label == "OK":
                st.success(f"✅ Part PASSED — Confidence: {pred_conf:.2f} (above {confidence_threshold:.2f})")
                action = "Continue to next stage"
            else:
                st.error(f"🚨 Part REJECTED — Defect: {defect_type}, Confidence: {pred_conf:.2f}")
                action = "Auto-eject part, flag for rework"
        else:
            st.warning(f"⚠️ UNCERTAIN — Confidence {pred_conf:.2f} below threshold {confidence_threshold:.2f} → Manual Review")
            action = "Operator inspects part visually"
        
        st.write(f"**Action:** {action}")
        st.progress(pred_conf, text=f"Confidence: {pred_conf:.0%}")

st.markdown("---")
st.subheader("📊 Production Line Dashboard")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Parts/Hour", 1200)
col2.metric("Defect Rate", "2.3%")
col3.metric("False Positive", "0.8%")
col4.metric("Throughput", "98.1%")

st.caption("Demo uses simulated defects. Integrate real cameras + trained model weights for production.")
