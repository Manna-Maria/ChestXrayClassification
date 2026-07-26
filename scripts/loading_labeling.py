import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
from torch.utils.data import Dataset
import pandas as pd
import os
from scripts.preprocess_histogram import preprocess_img













labels = ['NORMAL', 'DISEASED']  
def get_data(data_dir):
    data = []
    for label in labels:
        folder_path = os.path.join(data_dir, label)
        class_num = labels.index(label)  
        for filename in os.listdir(folder_path):
            img_path = os.path.join(folder_path, filename)
            try:
                processed = preprocess_img(img_path)
                if processed is not None:
                    data.append((processed, class_num))  
            except Exception as e:
                print(f"Error processing {filename}: {e}")
    return data'''

'''
from sklearn.model_selection import train_test_split
from scripts.loading_labeling import get_data
from scripts.generators import create_generators

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import Precision, Recall
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import seaborn as sns


def load_data_and_generators():
    data = get_data('E:/Project/data/divided_data')
    X, y = zip(*data)
    X = np.array(X)
    y = np.array(y)

    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

    train_generator, val_generator, test_generator = create_generators(
        X_train, y_train, X_val, y_val, X_test, y_test, batch_size=8
    )
    return X_train, y_train, X_val, y_val, X_test, y_test, train_generator, val_generator, test_generator

def build_model(input_shape=(128, 128, 1), learning_rate=1e-4):
    model = Sequential([
        Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(64, (3, 3), padding='same'),
        MaxPooling2D(pool_size=(2, 2)),
        Conv2D(64, (3, 3), padding='same'),
        MaxPooling2D(pool_size=(2, 2)),
        GlobalAveragePooling2D(), 
        Dense(128, activation='relu'),
        Dropout(0.5),  
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer=Adam(learning_rate=learning_rate),
                  loss='binary_crossentropy',                                         
                  metrics=['accuracy', Precision(), Recall()])                    
    return model

def training(y_train,train_generator,val_generator, test_generator):
    
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weights = dict(enumerate(class_weights))
    model = build_model()
    model.summary()

    #early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    checkpoint = ModelCheckpoint('best_model.h5', monitor='val_loss', save_best_only=True)

    history = model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=500,
        callbacks=[checkpoint],                                       
        class_weight=class_weights                         #removed early_stop
    )
    test_loss, test_acc, test_precision, test_recall = model.evaluate(test_generator)
    print(f"Test Accuracy: {test_acc:.4f}, Precision: {test_precision:.4f}, Recall: {test_recall:.4f}")
    return model, history

def plotting(history):
    plt.figure(figsize=(18, 5))

    plt.subplot(1, 3, 1)
    plt.plot(history.history['loss'], label='Train Loss', color='blue')
    plt.plot(history.history['val_loss'], label='Val Loss', color='orange')
    plt.title('Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 3, 2)
    plt.plot(history.history['accuracy'], label='Train Accuracy', color='green')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy', color='red')
    plt.title('Accuracy Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 3, 3)
    plt.plot(history.history['precision'], label='Train Precision', color='purple')
    plt.plot(history.history['val_precision'], label='Val Precision', color='magenta')
    plt.plot(history.history['recall'], label='Train Recall', linestyle='--', color='brown')
    plt.plot(history.history['val_recall'], label='Val Recall', linestyle='--', color='black')
    plt.title('Precision & Recall Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()

    plt.tight_layout()
    os.makedirs("plots", exist_ok=True)
    plt.savefig("plots/plotting.png")
    plt.show()

def cm(model, test_generator,y_true):
    y_pred_probs = model.predict(test_generator)
    y_pred = (y_pred_probs > 0.5).astype(int).reshape(-1)
    
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["Normal", "Disease"], yticklabels=["Normal", "Disease"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    os.makedirs("plots", exist_ok=True)
    plt.savefig("plots/confusion_matrix.png")
    plt.show()

    print(classification_report(y_true, y_pred, target_names=['NORMAL', 'DISEASE']))
 
def main():
    X_train, y_train, X_val, y_val, X_test, y_test, train_generator, val_generator, test_generator = load_data_and_generators()
    model, history = training(y_train,train_generator,val_generator, test_generator)
    plotting(history)
    cm(model,test_generator,y_test)

if __name__ == "__main__":
    main()