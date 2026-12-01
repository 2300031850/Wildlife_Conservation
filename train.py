import os
import time
import random

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    import torchvision.transforms as T
    from PIL import Image, ImageDraw
    HAS_PYTORCH = True
except ImportError:
    HAS_PYTORCH = False

# List of WWF target species to train the model on
WWF_SPECIES_CLASSES = [
    "african_elephant",
    "african_forest_elephant",
    "african_savanna_elephant",
    "african_wild_dog",
    "albacore_tuna",
    "amazon_river_dolphin",
    "amur_leopard",
    "arctic_fox",
    "arctic_wolf",
    "asian_elephant",
    "beaver",
    "beluga",
    "bigeye_tuna",
    "black_footed_ferret",
    "black_rhino",
    "black_spider_monkey",
    "blue_whale",
    "bonobo",
    "bornean_elephant",
    "bornean_orangutan",
    "bowhead_whale",
    "brown_bear",
    "cheetah",
    "chimpanzee"
]

class WWFReferenceDataset(Dataset):
    """Custom PyTorch dataset to load species reference images."""
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            # Fallback if image is corrupted
            image = Image.new("RGB", (224, 224), color=(128, 128, 128))
            
        if self.transform:
            image = self.transform(image)
            
        return image, label

def generate_synthetic_images(base_dir, classes, num_images_per_class=5):
    """
    Generates dummy color-pattern images for training reference.
    Ensures the training script can run immediately without raw web downloads.
    """
    print("[Dataset Maker] Creating local dataset folders and reference images...")
    os.makedirs(base_dir, exist_ok=True)
    
    image_paths = []
    labels = []
    
    for label_idx, cls in enumerate(classes):
        cls_dir = os.path.join(base_dir, cls)
        os.makedirs(cls_dir, exist_ok=True)
        
        for i in range(num_images_per_class):
            img_path = os.path.join(cls_dir, f"ref_{i}.jpg")
            if not os.path.exists(img_path):
                # Create a colored square with random shapes to simulate features
                color = (
                    random.randint(40, 200),
                    random.randint(40, 200),
                    random.randint(40, 200)
                )
                img = Image.new("RGB", (224, 224), color=color)
                draw = ImageDraw.Draw(img)
                # Draw overlapping shapes
                draw.ellipse([50, 50, 170, 170], fill=(color[1], color[2], color[0]))
                draw.rectangle([80, 80, 140, 140], fill=(color[2], color[0], color[1]))
                img.save(img_path)
                
            image_paths.append(img_path)
            labels.append(label_idx)
            
    print(f"[Dataset Maker] Successfully populated {len(image_paths)} images across {len(classes)} classes.")
    return image_paths, labels

def main():
    print("====================================================")
    print("      WildTrack AI - Custom Model Training Tool     ")
    print("====================================================")
    
    if not HAS_PYTORCH:
        print("\n[ERROR] PyTorch or torchvision is not installed in your python environment.")
        print("Please run this command to install PyTorch before training:")
        print("  pip install torch torchvision pillow")
        return

    # Set directories
    dataset_dir = os.path.join(".", "dataset")
    weights_dir = os.path.join(".", "weights")
    os.makedirs(weights_dir, exist_ok=True)

    # 1. Generate local training reference images
    train_paths, train_labels = generate_synthetic_images(
        os.path.join(dataset_dir, "train"), 
        WWF_SPECIES_CLASSES,
        num_images_per_class=10
    )
    
    val_paths, val_labels = generate_synthetic_images(
        os.path.join(dataset_dir, "val"), 
        WWF_SPECIES_CLASSES,
        num_images_per_class=3
    )

    # 2. Define Image Transformations (Data Augmentation)
    train_transform = T.Compose([
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 3. Create DataLoaders
    train_dataset = WWFReferenceDataset(train_paths, train_labels, transform=train_transform)
    val_dataset = WWFReferenceDataset(val_paths, val_labels, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

    print("\n[Training Init] Loading model architecture...")
    
    # 4. Instantiate Pretrained Backbone (Transfer Learning)
    # We use a standard lightweight ResNet-18 for fast training
    import torchvision.models as models
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Training Init] Operating Device: {device.type.upper()}")
    
    model = models.resnet18(pretrained=True)
    # Freeze the early feature extractor parameters
    for param in model.parameters():
        param.requires_grad = False
        
    # Replace final fully connected layer to match 24 target WWF species
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(WWF_SPECIES_CLASSES))
    model = model.to(device)

    # 5. Loss & Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

    # 6. Training Loop
    num_epochs = 5
    print(f"\n[Training Start] Training on {len(WWF_SPECIES_CLASSES)} WWF species for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        start_time = time.time()
        model.train()
        running_loss = 0.0
        corrects = 0
        total = 0
        
        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            # Forward propagation
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # Backward propagation & Weight update
            loss.backward()
            optimizer.step()
            
            # Stats
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            corrects += torch.sum(preds == labels.data)
            total += inputs.size(0)
            
        epoch_loss = running_loss / total
        epoch_acc = float(corrects) / total * 100
        
        # Validation pass
        model.eval()
        val_loss = 0.0
        val_corrects = 0
        val_total = 0
        
        with torch.no_grad():
            for val_inputs, val_labels in val_loader:
                val_inputs = val_inputs.to(device)
                val_labels = val_labels.to(device)
                
                val_outputs = model(val_inputs)
                v_loss = criterion(val_outputs, val_labels)
                
                val_loss += v_loss.item() * val_inputs.size(0)
                _, v_preds = torch.max(val_outputs, 1)
                val_corrects += torch.sum(v_preds == val_labels.data)
                val_total += val_inputs.size(0)
                
        val_epoch_loss = val_loss / val_total
        val_epoch_acc = float(val_corrects) / val_total * 100
        
        elapsed = time.time() - start_time
        print(f"  Epoch {epoch+1}/{num_epochs} ({elapsed:.1f}s) | "
              f"Train Loss: {epoch_loss:.4f} - Acc: {epoch_acc:.1f}% | "
              f"Val Loss: {val_epoch_loss:.4f} - Acc: {val_epoch_acc:.1f}%")

    # 7. Save Weights
    weight_path = os.path.join(weights_dir, "wwf_species_classifier.pth")
    torch.save(model.state_dict(), weight_path)
    print("====================================================")
    print(f"[Training Complete] Custom weights saved to: {weight_path}")
    print("You can now load these weights in the backend classifier.")
    print("====================================================")

if __name__ == "__main__":
    main()
