import os
import sys
import yaml
import streamlit as st
from PIL import Image
import torch
import json
from torchvision import transforms

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from src.models.model import get_model

st.set_page_config(page_title="Landmark Detection App", page_icon="🌍", layout="centered")

@st.cache_resource
def load_app_model():
    with open("config/default.yaml", "r") as f:
        config = yaml.safe_load(f)
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model(
        num_classes=config['training']['num_classes'],
        backbone=config['model']['backbone'],
        pretrained=False
    )
    
    model_path = os.path.join(config['paths']['model_save_dir'], config['paths']['best_model_name'])
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()
    
    mapping_path = os.path.join(config['dataset']['processed_data_dir'], "label_mapping.json")
    if os.path.exists(mapping_path):
        with open(mapping_path, 'r') as f:
            mapping = json.load(f)
    else:
        mapping = {str(i): f"Class {i}" for i in range(config['training']['num_classes'])}
        
    return model, mapping, config, device

def predict_ui(image, model, mapping, config, device, top_k=3):
    img_size = config['dataset'].get('image_size', 224)
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    input_tensor = transform(image.convert('RGB')).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)[0]
        
    top_k_probs, top_k_indices = torch.topk(probs, min(top_k, config['training']['num_classes']))
    
    results = []
    for p, idx in zip(top_k_probs, top_k_indices):
        class_idx = str(idx.item())
        original_class = mapping.get(class_idx, class_idx)
        results.append({
            'label': f"Landmark {original_class}",
            'confidence': float(p.item())
        })
        
    return results

def main():
    st.title("🌍 Landmark Detection using Deep Learning")
    st.markdown("""
        Upload an image of a landmark, and our model will predict what it is! 
        This is powered by a transfer learning model trained on a subset of Landmark images.
    """)
    
    # Load model and config safely
    try:
        model, mapping, config, device = load_app_model()
    except Exception as e:
        st.error(f"Error loading model. Make sure you have trained a model and config is present. Error: {e}")
        return

    st.sidebar.title("Model Information")
    st.sidebar.info(f"**Backbone:** {config['model']['backbone']}")
    st.sidebar.info(f"**Total Classes Supported:** {config['training']['num_classes']}")
    st.sidebar.info(f"**Device:** {device}")

    uploaded_file = st.file_uploader("Choose a landmark image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption='Uploaded Image', use_column_width=True)
        
        st.markdown("### Analyzing Image...")
        with st.spinner("Running deep learning model..."):
            predictions = predict_ui(image, model, mapping, config, device)
            
        st.success("Prediction Complete!")
        
        st.markdown("### Top Predictions")
        for i, pred in enumerate(predictions):
            st.write(f"**{i+1}. {pred['label']}**")
            st.progress(pred['confidence'])
            st.write(f"{pred['confidence']*100:.2f}%")

if __name__ == "__main__":
    main()
