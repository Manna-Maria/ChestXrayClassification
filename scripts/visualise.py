import matplotlib.pyplot as plt
import numpy as np
import math
import seaborn as sns

def show_samples(X, y, class_names, num_samples=9):
    plt.figure(figsize=(12, 6))
    
    rows = math.ceil(math.sqrt(num_samples))
    cols = math.ceil(num_samples / rows)

    for i in range(num_samples):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(X[i].squeeze(), cmap='gray')
        label = class_names[y[i]]
        plt.title(label)
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def plot_class_distribution(y, class_names):
    y = np.array(y)
    counts = [np.sum(y == label) for label in class_names]
    labels = [class_names[label] for label in class_names]
    plt.figure(figsize=(6, 4))
    sns.barplot(x=labels, y=counts)
    plt.title("Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.show()
