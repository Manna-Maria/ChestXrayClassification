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
    def __init__(self, csv_file, image_dir, transform=None):
        self.df = pd.read_csv(csv_file)
        self.image_dir = image_dir
        self.transform = transform
        self.df = self.df.reset_index(drop=True)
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
        return img, label
    
# ----------- Hybrid Loss Function -----------
def total_loss_fn(pred, label):
    ce_loss = F.cross_entropy(pred, label)
    return ce_loss 

class HybridXrayModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 2)  

    def forward(self, x):
        return self.backbone(x)

def train_model(model, dataloader, optimizer, mu_tensor, thickness_tensor,num_epochs=200):
    model.train()
    losses = []
    grad_norms = []
    lrs = []
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            preds = model(images)
            loss = total_loss_fn(preds, labels, images, mu_tensor, thickness_tensor)
            loss.backward()
            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)  
                    total_norm += param_norm.item() ** 2
            total_norm = total_norm ** 0.5  

            optimizer.step()
            current_lr = optimizer.param_groups[0]['lr']
            losses.append(loss.item())
            grad_norms.append(total_norm)
            lrs.append(current_lr)
            print(f"Loss: {loss.item():.4f}|Learning Rate:{current_lr:.6f}|GradNorm: {total_norm:.4f}")
    return losses, lrs, grad_norms
    
if __name__ == "__main__":
    csv_file = "data/filtered_data/filtered_labels.csv" 
    image_dir = "data/cleaned_images"  
    dataset = XrayDataset(csv_file=csv_file, image_dir=image_dir)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridXrayModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    mu_tensor = torch.tensor(0.15).to(device)
    thickness_tensor = torch.tensor(2.0).to(device) 
    losses, lrs, grad_norms = train_model(model, dataloader, optimizer, mu_tensor, thickness_tensor,num_epochs=5)
    torch.save(model.state_dict(), "hybrid_xray_model.pth")
    
    plt.figure(figsize=(15, 4))

    plt.subplot(1, 3, 1)
    plt.plot(losses, label='Loss', color='red')
    plt.title("Loss per Batch")
    plt.xlabel("Batch")
    plt.ylabel("Loss")
    plt.grid(True)

    plt.subplot(1, 3, 2)
    plt.plot(grad_norms, label='GradNorm', color='blue')
    plt.title("Gradient Norm per Batch")
    plt.xlabel("Batch")
    plt.ylabel("Gradient Norm")
    plt.grid(True)

    plt.subplot(1, 3, 3)
    plt.plot(lrs, label='Learning Rate', color='green')
    plt.title("Learning Rate per Batch")
    plt.xlabel("Batch")
    plt.ylabel("LR")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("plots/training_metrics.png")
    plt.show()
