import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import MobileNet_V2_Weights

def get_model(num_classes: int, backbone: str = "mobilenet_v2", pretrained: bool = True):
    """
    Constructs the model architecture.
    """
    if backbone.lower() == "mobilenet_v2":
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        
        # Replace the classifier head
        # In mobilenet_v2, model.classifier is a Sequential where the second element is the Linear layer
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        
    elif backbone.lower() == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        
        # In efficientnet, classifier has a Dropout and a Linear
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        
    elif backbone.lower() == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        
        # In resnet18, it's model.fc
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        
    else:
        raise ValueError(f"Backbone {backbone} is not supported.")
        
    return model

if __name__ == "__main__":
    # Test model creation
    model = get_model(num_classes=5)
    print(model)
    x = torch.randn(1, 3, 224, 224)
    out = model(x)
    print(f"Output shape: {out.shape}")
