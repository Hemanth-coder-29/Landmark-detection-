import os
import sys
import yaml
import copy
import argparse
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

# Handle path since this will be run from project root
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

from src.data.dataset import LandmarkDataset
from src.models.model import get_model

def load_config(config_path="config/default.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def train_model():
    config = load_config()
    
    # 1. Setup DataLoaders
    train_dataset = LandmarkDataset(os.path.join(config['dataset']['processed_data_dir'], "cleaned_metadata.csv"), split="train")
    val_dataset = LandmarkDataset(os.path.join(config['dataset']['processed_data_dir'], "cleaned_metadata.csv"), split="val")
    
    batch_size = config['training'].get('batch_size', 16)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    # 2. Setup Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = get_model(
        num_classes=config['training']['num_classes'],
        backbone=config['model']['backbone'],
        pretrained=config['model']['pretrained']
    )
    model = model.to(device)
    
    # 3. Setup Optimizer & Loss function
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['training'].get('learning_rate', 1e-3))
    
    # Optional: Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=3)
    
    # 4. Training Loop
    epochs = config['training'].get('epochs', 10)
    best_val_loss = float('inf')
    best_model_wts = copy.deepcopy(model.state_dict())
    
    patience = 5
    patience_counter = 0
    
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        print("-" * 10)
        
        # Each epoch has a training and validation phase
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()  # Set model to training mode
                dataloader = train_loader
            else:
                model.eval()   # Set model to evaluate mode
                dataloader = val_loader

            running_loss = 0.0
            running_corrects = 0

            # Iterate over data.
            for inputs, labels in tqdm(dataloader, desc=f"{phase} phase"):
                inputs = inputs.to(device)
                labels = labels.to(device)

                # zero the parameter gradients
                optimizer.zero_grad()

                # forward
                # track history if only in train
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    # backward + optimize only if in training phase
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                # statistics
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / len(dataloader.dataset)
            epoch_acc = running_corrects.double() / len(dataloader.dataset)

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')
            
            history[f'{phase}_loss'].append(epoch_loss)
            history[f'{phase}_acc'].append(epoch_acc.item())

            # deep copy the model
            if phase == 'val':
                scheduler.step(epoch_loss)
                
                if epoch_loss < best_val_loss:
                    best_val_loss = epoch_loss
                    best_model_wts = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1

        if patience_counter >= patience:
            print("Early stopping triggered due to no improvement in validation loss.")
            break

    print(f'Best val loss: {best_val_loss:4f}')
    
    # 5. Save best model
    # load best model weights
    model.load_state_dict(best_model_wts)
    os.makedirs(config['paths']['model_save_dir'], exist_ok=True)
    save_path = os.path.join(config['paths']['model_save_dir'], config['paths']['best_model_name'])
    torch.save(model.state_dict(), save_path)
    print(f"Saved best model to {save_path}")
    
    # 6. Plot curves
    os.makedirs(config['paths']['plots_save_dir'], exist_ok=True)
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.legend()
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Acc')
    plt.plot(history['val_acc'], label='Val Acc')
    plt.legend()
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    
    plot_path = os.path.join(config['paths']['plots_save_dir'], "training_curves.png")
    plt.savefig(plot_path)
    print(f"Saved training curve plots to {plot_path}")

if __name__ == '__main__':
    train_model()
