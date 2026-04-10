import os
import random
import uuid
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

def create_mock_dataset(num_classes=5, num_images_per_class=20, base_dir="data/raw"):
    images_dir = os.path.join(base_dir, "images")
    metadata_path = os.path.join(base_dir, "train.csv")
    
    os.makedirs(images_dir, exist_ok=True)
    
    data = []
    
    # Pre-defined colors for basic differentiation
    colors = [
        "red", "green", "blue", "orange", "purple", 
        "cyan", "magenta", "yellow", "pink", "brown"
    ]
    
    for class_idx in range(num_classes):
        landmark_id = class_idx  # Simple landmark ID
        class_color = colors[class_idx % len(colors)]
        
        for i in range(num_images_per_class):
            # Generate a 16-character hex ID (similar to Google Landmark)
            img_id = uuid.uuid4().hex[:16]
            
            # create complex path: /a/b/c/abc...jpg
            if len(img_id) >= 3:
                subdir_path = os.path.join(images_dir, img_id[0], img_id[1], img_id[2])
            else:
                subdir_path = images_dir
                
            os.makedirs(subdir_path, exist_ok=True)
            img_filename = f"{img_id}.jpg"
            img_path = os.path.join(subdir_path, img_filename)
            
            # Create a simple synthetic image
            img = Image.new('RGB', (224, 224), color=class_color)
            d = ImageDraw.Draw(img)
            
            # Add some randomness to the image so they aren't completely identical
            shape_choice = random.choice(['circle', 'rectangle', 'line'])
            w = random.randint(50, 150)
            h = random.randint(50, 150)
            x = random.randint(0, 100)
            y = random.randint(0, 100)
            
            outline_color = (random.randint(0,255), random.randint(0,255), random.randint(0,255))
            if shape_choice == 'circle':
                d.ellipse([x, y, x+w, y+h], outline=outline_color, width=5)
            elif shape_choice == 'rectangle':
                d.rectangle([x, y, x+w, y+h], outline=outline_color, width=5)
            else:
                d.line([x, y, x+w, y+h], fill=outline_color, width=5)
                
            # Add text
            d.text((10, 10), f"Landmark {landmark_id}", fill="white")
            d.text((10, 30), f"ID: {img_id[:6]}", fill="white")
            
            img.save(img_path)
            
            # Record metadata
            data.append({
                "id": img_id,
                "url": f"http://dummy.url/{img_id}.jpg", # Dummy URL
                "landmark_id": landmark_id
            })
            
    # Also add some "missing" images to the metadata to test preprocessing robustness
    for missing_i in range(5):
        img_id = uuid.uuid4().hex[:16]
        data.append({
            "id": img_id,
            "url": f"http://dummy.url/{img_id}.jpg",
            "landmark_id": random.randint(0, num_classes-1)
        })
        
    df = pd.DataFrame(data)
    # Shuffle the dataframe
    df = df.sample(frac=1).reset_index(drop=True)
    df.to_csv(metadata_path, index=False)
    print(f"Mock dataset generated at {base_dir}")
    print(f"Total images recorded in CSV: {len(df)}")
    print(f"Total missing images intentionally added: 5")

if __name__ == "__main__":
    create_mock_dataset(num_classes=5, num_images_per_class=20)
