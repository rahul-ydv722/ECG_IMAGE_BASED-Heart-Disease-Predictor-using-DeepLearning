import streamlit as st
from PIL import Image
from inference import ECGPredictor
import pandas as pd
import tempfile
import os
import matplotlib.pyplot as plt

st.set_page_config(page_title="ECG Classifier", page_icon="🫀", layout="centered")
st.title("🫀 ECG Image-Based Classifier")
st.caption("Research/education use only. Not a medical device.")


# Sidebar settings
st.sidebar.header("Settings")
threshold = st.sidebar.slider(
    "Confidence Threshold (for rejecting non-ECG images)", 
    0.1, 0.99, 0.7, 0.01
)

# ✅ Grad-CAM toggle
show_gradcam = st.sidebar.checkbox("Show Grad-CAM Heatmap", value=True)

# Button to clear history
if "results_log" not in st.session_state:
    st.session_state["results_log"] = []

if st.sidebar.button("Clear History"):
    st.session_state["results_log"] = []

@st.cache_resource
def load_predictor(threshold):
    return ECGPredictor(threshold=threshold)

predictor = load_predictor(threshold)

# Batch file uploader
uploaded_files = st.file_uploader(
    "Upload one or more ECG images (PNG/JPG/JPEG)", 
    type=["png", "jpg", "jpeg"], 
    accept_multiple_files=True
)

if uploaded_files:
    for uploaded in uploaded_files:
        img = Image.open(uploaded)
        st.image(img, caption=f"Input: {uploaded.name}", use_container_width=True)

        # Predict
        if img.mode != "RGB":
            img = img.convert("RGB")
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            img.save(tmp.name)
            pred_class, pred_conf, probs = predictor.predict_image(tmp.name)

        # Show results
        if pred_class == "Not an ECG":
            st.warning(f"⚠️ {uploaded.name} is not an ECG (confidence {pred_conf:.2f}).")
            status = "Rejected"
        else:
            st.success(f"Prediction for {uploaded.name}: {pred_class} (confidence {pred_conf:.2f})")
            status = "Accepted"

            # Display probabilities
            st.subheader(f"Class Probabilities for {uploaded.name}")
            df = pd.DataFrame(list(probs.items()), columns=["Class", "Probability"])
            st.bar_chart(df.set_index("Class"))

            # ✅ Grad-CAM (optional)
            if show_gradcam:
                st.subheader("Explainability: Grad-CAM Heatmap")
                gradcam_img = predictor.generate_gradcam(tmp.name)

                col1, col2 = st.columns(2)
                with col1:
                    st.image(Image.open(tmp.name), caption="Original ECG", use_container_width=True)
                with col2:
                    st.image(gradcam_img, caption="Grad-CAM Heatmap", use_container_width=True)

        # Save to history
        st.session_state["results_log"].append({
            "File": uploaded.name,
            "Prediction": pred_class,
            "Confidence": round(pred_conf, 2),
            "Status": status
        })

# Show results log
if st.session_state["results_log"]:
    st.subheader("📊 Prediction History")
    log_df = pd.DataFrame(st.session_state["results_log"])
    st.dataframe(log_df, use_container_width=True)

    # Download button
    csv = log_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "📥 Download Prediction History",
        data=csv,
        file_name="ecg_predictions.csv",
        mime="text/csv",
    )

    # Summary metrics
    st.subheader("Summary")
    total = len(log_df)
    not_ecg = (log_df["Prediction"] == "Not an ECG").sum()
    st.metric("Total Uploads", total)
    st.metric("Rejected (Not ECG)", not_ecg)
    st.metric("Valid ECGs", total - not_ecg)

    # Confidence histogram
    st.subheader("Confidence Distribution")
    fig, ax = plt.subplots()
    ax.hist(log_df["Confidence"], bins=10, color="skyblue", edgecolor="black")
    ax.set_xlabel("Confidence Score")
    ax.set_ylabel("Number of Predictions")
    st.pyplot(fig)

# Expandable section
with st.expander("ℹ️ How this works"):
    st.write("""
    This model is based on a ResNet-18 CNN trained on ECG images.  
    It classifies ECGs into categories.  
    A confidence threshold is used to reject non-ECG images.  
    Grad-CAM heatmaps highlight which ECG regions influenced the prediction.  
    This tool is for research/education use only — **not a medical device**.
    """)
