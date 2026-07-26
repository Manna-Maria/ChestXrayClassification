import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from torchvision import models, transforms
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, ConfusionMatrixDisplay


def preprocess_img(image_path, img_size=(224, 224), to_rgb=True):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, img_size)
    img = cv2.bilateralFilter(img, 9, 75, 75)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img = clahe.apply(img)
    img = img.astype(np.float32) / 255.0
    if to_rgb:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img

class XrayDataset(Dataset):
    def __init__(self,dataframe,image_dir, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.image_dir = image_dir
        self.transform = transform
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_path = os.path.join(self.image_dir, row['Image Index'])
        img = preprocess_img(image_path)  
        img = torch.tensor(img).permute(2, 0, 1)  
        img = (img - 0.5) / 0.5  
        finding = row['Finding Labels']
        label = 0 if finding.strip() == 'No Finding' else 1
        label = torch.tensor(label).long()
        return img, torch.tensor(label).long()    
    
# ----------- Physics-Informed Loss -----------
def physics_loss(intensity, mu, thickness):
    predicted_I = torch.exp(-mu * thickness)
    predicted_I = predicted_I.expand_as(intensity)
    return F.mse_loss(intensity, predicted_I)

# ----------- Symmetry Loss -----------
def symmetry_loss(image_tensor):
    _, _, H, W = image_tensor.shape
    left = image_tensor[:, :, :, :W // 2]
    right = torch.flip(image_tensor[:, :, :, W // 2:], dims=[3])
    return F.mse_loss(left, right)

# ----------- Hybrid Loss Function -----------
def total_loss_fn(pred, label, input_image, mu_tensor, thickness_tensor, lambda_sym=0.1, lambda_phys=0.1):
    ce_loss = F.cross_entropy(pred, label)
    sym_loss = symmetry_loss(input_image)
    phys_loss = physics_loss(input_image, mu_tensor, thickness_tensor)
    return ce_loss + lambda_sym * sym_loss + lambda_phys * phys_loss

class HybridXrayModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 2)  

    def forward(self, x):
        return self.backbone(x)

def evaluate(model, dataloader, device, show_confusion_matrix=False,save_path ='plots/confusion_matrix.png'):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds)
    rec = recall_score(all_labels, all_preds)

    if show_confusion_matrix:
        cm = confusion_matrix(all_labels, all_preds)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Finding", "Diseased"])
        disp.plot(cmap='Blues', values_format='d')
        plt.title("Confusion Matrix")
        plt.grid(False)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.show()

    return acc, prec, rec


def train_model(model, train_loader, val_loader, optimizer, mu_tensor, thickness_tensor, device, num_epochs=10):
    model.train()
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        total_loss = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            preds = model(images)
            loss = total_loss_fn(preds, labels, images, mu_tensor, thickness_tensor)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_train_loss = total_loss / len(train_loader)

        val_acc, val_prec, val_rec = evaluate(model, val_loader, device)
        print(f"Train Loss: {avg_train_loss:.4f} | Val Acc: {val_acc:.4f} | Precision: {val_prec:.4f} | Recall: {val_rec:.4f}")
    
if __name__ == "__main__":
    csv_file = "data/filtered_data/filtered_labels.csv" 
    image_dir = "data/cleaned_images"  
    df = pd.read_csv(csv_file)

    df['Finding Labels'] = df['Finding Labels'].apply(lambda x: 'No Finding' if x.strip() == 'No Finding' else 'Diseased')
    train_df, temp_df = train_test_split(df, test_size=0.30, random_state=42, stratify=df['Finding Labels'])
    val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_df['Finding Labels'])

    train_dataset = XrayDataset(train_df, image_dir)
    val_dataset = XrayDataset(val_df, image_dir)
    test_dataset = XrayDataset(test_df, image_dir)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridXrayModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    mu_tensor = torch.tensor(0.15).to(device)
    thickness_tensor = torch.tensor(2.0).to(device) 
    train_model(model, train_loader, val_loader, optimizer, mu_tensor, thickness_tensor, device, num_epochs=5)

    torch.save(model.state_dict(), "hybrid_xray_model.pth")

    test_acc, test_prec, test_rec = evaluate(model, test_loader, device,show_confusion_matrix=True,save_path="plots/confusion_matrix.png")
    print(f"\nTest Accuracy: {test_acc:.4f}")
    print(f"Test Precision: {test_prec:.4f}")
    print(f"Test Recall: {test_rec:.4f}")
    
    

    