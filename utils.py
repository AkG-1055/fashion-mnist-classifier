from PIL import Image
import numpy as np
import torch

def preprocess_image(uploaded_file):
    image = Image.open(uploaded_file).convert('L')  # ✅ FIX HERE
    image = image.resize((28, 28))
    image = np.array(image) / 255.0
    image = torch.tensor(image, dtype=torch.float32)
    image = image.unsqueeze(0).unsqueeze(0)
    return image