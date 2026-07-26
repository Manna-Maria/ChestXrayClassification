import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
from train_model import preprocess_img, HybridXrayModel  
import matplotlib.pyplot as plt

def predict_image(image_path, model_path="hybrid_xray_model.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    img = preprocess_img(image_path)
    img_tensor = torch.tensor(img).permute(2, 0, 1).unsqueeze(0) 
    img_tensor = (img_tensor - 0.5) / 0.5 
    img_tensor = img_tensor.to(device).float()

    model = HybridXrayModel().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    with torch.no_grad():
        output = model(img_tensor)
        prob = torch.softmax(output, dim=1)
        pred_label = torch.argmax(prob, dim=1).item()
        confidence = prob[0, pred_label].item()

    label_name = "No Finding" if pred_label == 0 else "Diseased"
    print(f"Prediction: {label_name} (Confidence: {confidence:.2f})")
    return label_name, confidence

img_path = "E:/Project/data/filtered_data/filtered_images/00000001_000.png"  
predict_image(img_path)
