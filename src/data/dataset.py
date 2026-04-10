import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class LandmarkDataset(Dataset):
    def __init__(self, metadata_path, split="train", img_size=224):
        """
        Args:
            metadata_path (str): Path to the cleaned_metadata.csv file
            split (str): 'train', 'val', or 'test'. Will filter the dataset based on this.
            img_size (int): Image size to resize to.
        """
        self.df = pd.read_csv(metadata_path)
        
        if split in ['train', 'val']:
            self.df = self.df[self.df['split'] == split].reset_index(drop=True)
            
        self.split = split
        self.img_size = img_size
        
        # Define Transforms based on split
        if self.split == "train":
            # Data Augmentation for training
            self.transform = transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2), # Minor color adjustments
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            # Just resize and normalize for validation / inference
            self.transform = transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row['local_path']
        label = row['encoded_label']
        
        # We ensure the image is RGB to avoid 1-channel grayscale or 4-channel RGBA issues
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            # In case the file got corrupted or removed after preprocessing
            print(f"Error loading image {img_path}: {e}")
            # return a black dummy image in the worst case to not crash training loop
            image = Image.new('RGB', (self.img_size, self.img_size), (0, 0, 0))
            
        if self.transform:
            image = self.transform(image)
            
        return image, label

if __name__ == "__main__":
    # Sanity check
    ds = LandmarkDataset("data/processed/cleaned_metadata.csv", split="train")
    img, lbl = ds[0]
    print(f"Dataset length: {len(ds)}")
    print(f"Image tensor shape: {img.shape}")
    print(f"Label: {lbl}")
