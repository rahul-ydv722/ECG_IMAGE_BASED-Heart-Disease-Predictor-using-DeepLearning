🫀 ECG Image-Based Heart Disease Predictor
📌 Project Overview

This project is a deep learning–based ECG image classifier built with PyTorch and deployed using Streamlit.
It classifies ECG images into categories (e.g., Normal, Abnormal, Arrhythmia) and includes features like:

⚡ Batch predictions

🚫 Rejection of non-ECG images

📊 Confidence score visualization (bar chart + histogram)

🔎 Explainability via Grad-CAM heatmaps

📝 Prediction history export (CSV)

📂 Project Structure
├── app.py                # Streamlit frontend
├── train.py              # Training script for the model
├── inference.py          # Model loading + prediction + Grad-CAM
├── models/
│   ├── ecg_model.pth     # Trained model weights
│   └── class_indices.json # Class label mapping
├── sample_images/        # Example ECG images
└── README.md             # Project documentation

⚙️ Installation

Clone the repository:

git clone https://github.com/your-username/ecg-predictor.git
cd ecg-predictor


Create a virtual environment & install requirements:

pip install -r requirements.txt

🚀 Usage

Run the Streamlit app:

streamlit run app.py


Open your browser at http://localhost:8501

🎯 Features

Upload one or more ECG images for classification.

Sidebar settings:

Adjust confidence threshold (reject non-ECG).

Toggle Grad-CAM explainability.

Visualization:

Class probability bar chart.

Confidence distribution histogram.

Grad-CAM heatmap overlay on ECG.

Download prediction history as .csv.


🧠 Model Details

Base architecture: ResNet-18 (pretrained on ImageNet).

Fine-tuned on ECG image dataset.

Loss: Cross-entropy

Optimizer: Adam

⚠️ Disclaimer

This project is for educational and research purposes only.
It is NOT a medical device and should not be used for diagnosis.

✨ Developed as part of a PBL project by Rahul Kumar Yadav 