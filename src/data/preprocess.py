import os
import json
import yaml
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

def load_config(config_path="config/default.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def construct_image_path(img_id, base_dir="data/raw/images"):
    """
    Simulates Google Landmark Dataset path generation.
    Checks nested path first, then flat path.
    """
    img_id = str(img_id)
    if len(img_id) >= 3:
        nested_path = os.path.join(base_dir, img_id[0], img_id[1], img_id[2], f"{img_id}.jpg")
        if os.path.exists(nested_path):
            return nested_path
            
    flat_path = os.path.join(base_dir, f"{img_id}.jpg")
    if os.path.exists(flat_path):
        return flat_path
        
    return None

def preprocess_data():
    config = load_config()
    
    raw_dir = config["dataset"]["raw_data_dir"]
    processed_dir = config["dataset"]["processed_data_dir"]
    metadata_filename = config["dataset"]["metadata_filename"]
    
    metadata_path = os.path.join(raw_dir, metadata_filename)
    images_base_dir = os.path.join(raw_dir, "images")
    
    print(f"Loading metadata from {metadata_path}")
    if not os.path.exists(metadata_path):
        print(f"Error: Metadata file {metadata_path} not found.")
        return
        
    df = pd.read_csv(metadata_path)
    print(f"Initial rows: {len(df)}")
    
    # 1. Filter existing images and build valid paths
    print("Verifying image files exist locally...")
    valid_paths = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        img_path = construct_image_path(row['id'], images_base_dir)
        valid_paths.append(img_path)
        
    df['local_path'] = valid_paths
    
    # Drop rows where images are missing
    df_clean = df.dropna(subset=['local_path']).copy()
    print(f"Rows after filtering missing images: {len(df_clean)} (Removed {len(df) - len(df_clean)})")
    
    # 2. Encode Labels
    print("Encoding labels...")
    le = LabelEncoder()
    df_clean['encoded_label'] = le.fit_transform(df_clean['landmark_id'])
    
    # Save label mapping for inference
    label_mapping = {int(class_idx): int(original_id) for class_idx, original_id in enumerate(le.classes_)}
    mapping_path = os.path.join(processed_dir, "label_mapping.json")
    with open(mapping_path, 'w') as f:
        json.dump(label_mapping, f, indent=4)
        
    # Dynamically update config num_classes
    num_classes = len(le.classes_)
    config["training"]["num_classes"] = num_classes
    with open("config/default.yaml", "w") as f:
        yaml.dump(config, f)
    print(f"Found {num_classes} unique classes. Updated config/default.yaml")
    
    # 3. Train / Validation split
    # Stratified split to ensure class balance validation
    train_df, val_df = train_test_split(
        df_clean, 
        test_size=0.2, 
        stratify=df_clean['encoded_label'],
        random_state=42
    )
    
    train_df['split'] = 'train'
    val_df['split'] = 'val'
    
    final_df = pd.concat([train_df, val_df])
    final_csv_path = os.path.join(processed_dir, "cleaned_metadata.csv")
    final_df.to_csv(final_csv_path, index=False)
    
    print(f"Saved processed metadata to {final_csv_path}")
    print(f"Train samples: {len(train_df)}")
    print(f"Val samples: {len(val_df)}")

if __name__ == "__main__":
    preprocess_data()
