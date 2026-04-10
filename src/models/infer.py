import os
import sys
import yaml
import json
import torch
from torchvision import transforms
from PIL import Image
import argparse

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.models.model import get_model

def load_config(config_path="config/default.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def predict(image_path, top_k=3):
    config = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Setup Model
    model = get_model(
        num_classes=config['training']['num_classes'],
        backbone=config['model']['backbone'],
        pretrained=False
    )
    
    model_path = os.path.join(config['paths']['model_save_dir'], config['paths']['best_model_name'])
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()
    
    # Transforms
    img_size = config['dataset'].get('image_size', 224)
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # Load Mapping
    mapping_path = os.path.join(config['dataset']['processed_data_dir'], "label_mapping.json")
    if os.path.exists(mapping_path):
        with open(mapping_path, 'r') as f:
            mapping = json.load(f)
    else:
        mapping = {str(i): str(i) for i in range(config['training']['num_classes'])}
        
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)[0]
        
    # Get top K
    top_k_probs, top_k_indices = torch.topk(probs, min(top_k, config['training']['num_classes']))
    
    results = []
    for p, idx in zip(top_k_probs, top_k_indices):
        class_idx = str(idx.item())
        original_class = mapping.get(class_idx, class_idx)
        results.append({
            'label': original_class,
            'confidence': p.item()
        })
        
    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Predict single image")
    parser.add_argument("image_path", type=str, help="Path to image")
    parser.add_argument("--top_k", type=int, default=3, help="Top K predictions")
    args = parser.parse_args()
    
    if not os.path.exists(args.image_path):
        print(f"Error: image {args.image_path} not found.")
        sys.exit(1)
        
    predictions = predict(args.image_path, args.top_k)
    print(f"\nPredictions for {args.image_path}:")
    for i, pred in enumerate(predictions):
        print(f"{i+1}. Class: {pred['label']} | Confidence: {pred['confidence']*100:.2f}%")
