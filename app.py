import streamlit as st
import torch
import torch.nn.functional as F
from model_arch import CNN
from utils import preprocess_image
import pandas as pd

# Load model
model = CNN()
model.load_state_dict(torch.load("model/fashion_model.pth", map_location=torch.device('cpu')))
model.eval()

class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress",
    "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

st.set_page_config(page_title="Fashion Classifier")

st.title("👕 Fashion Item Classifier ")

st.markdown("Upload a clothing image to classify 👇")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

try:
    image = preprocess_image(uploaded_file)
except:
    st.error("Invalid image format")
    
if uploaded_file is not None:
    st.image(uploaded_file, caption="Uploaded Image", width=300)

    image = preprocess_image(uploaded_file)

    with torch.no_grad():
        outputs = model(image)
        probabilities = F.softmax(outputs, dim=1)
        top3_prob, top3_idx = torch.topk(probabilities, 3)

        predicted = top3_idx[0][0]
        confidence = top3_prob[0][0]

        for i in range(3):
            st.write(f"{class_names[top3_idx[0][i]]}: {top3_prob[0][i].item():.6f}")

    probs = probabilities.squeeze().numpy()
    df = pd.DataFrame({
        "Class": class_names,
        "Confidence": probs
    })

    st.subheader(f"Prediction: {class_names[predicted.item()]}")
    st.write(f"Confidence: {confidence.item():.6f}")
    st.bar_chart(df.set_index("Class"))

    st.write(probabilities.detach().numpy())