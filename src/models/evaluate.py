import os
import sys
import yaml
import json
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

from src.data.dataset import LandmarkDataset
from src.models.model import get_model

def load_config(config_path="config/default.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def evaluate_model():
    config = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Setup DataLoader
    val_dataset = LandmarkDataset(os.path.join(config['dataset']['processed_data_dir'], "cleaned_metadata.csv"), split="val")
    val_loader = DataLoader(val_dataset, batch_size=config['training'].get('batch_size', 16), shuffle=False, num_workers=0)
    
    # 2. Setup Model
    model = get_model(
        num_classes=config['training']['num_classes'],
        backbone=config['model']['backbone'],
        pretrained=False  # Keep false initially, load from weights
    )
    
    model_path = os.path.join(config['paths']['model_save_dir'], config['paths']['best_model_name'])
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []

    # 3. Predict
    with torch.no_grad():
        for inputs, labels in tqdm(val_loader, desc="Evaluating"):
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
    # Calculate Top-K Accuracy
    k = min(3, config['training']['num_classes'])
    top_k_correct = 0
    for prob, label in zip(all_probs, all_labels):
        top_k_indices = np.argsort(prob)[-k:]
        if label in top_k_indices:
            top_k_correct += 1
            
    top_k_acc = top_k_correct / len(all_labels)
    acc = np.mean(np.array(all_preds) == np.array(all_labels))
    
    print("-" * 30)
    print(f"Accuracy: {acc:.4f}")
    print(f"Top-{k} Accuracy: {top_k_acc:.4f}")
    print("-" * 30)
    
    # 4. Classification Report
    print(classification_report(all_labels, all_preds))
    
    # 5. Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # Load mapping to display original IDs if wanted, or just class 0..N
    mapping_path = os.path.join(config['dataset']['processed_data_dir'], "label_mapping.json")
    if os.path.exists(mapping_path):
        with open(mapping_path, 'r') as f:
            mapping = json.load(f)
        class_names = [f"Class {i}\n({mapping[str(i)]})" for i in range(len(mapping))]
    else:
        class_names = [str(i) for i in range(config['training']['num_classes'])]

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    
    plot_path = os.path.join(config['paths']['plots_save_dir'], "confusion_matrix.png")
    plt.savefig(plot_path)
    print(f"Confusion matrix saved to {plot_path}")

if __name__ == '__main__':
    evaluate_model()
