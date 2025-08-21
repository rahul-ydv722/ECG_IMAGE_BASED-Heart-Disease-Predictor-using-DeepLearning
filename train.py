import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.models import resnet18, ResNet18_Weights
from torch.utils.data import DataLoader, random_split
import json
import os

# --------------------------
# Paths
# --------------------------
train_dir = "data/train"
model_path = "models/ecg_model.pth"
class_indices_path = "models/class_indices.json"

# --------------------------
# Data transforms (with augmentation)
# --------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# --------------------------
# Load dataset
# --------------------------
full_dataset = datasets.ImageFolder(train_dir, transform=transform)

# Save class mapping
class_indices = {cls_name: idx for idx, cls_name in enumerate(full_dataset.classes)}
os.makedirs("models", exist_ok=True)
with open(class_indices_path, "w") as f:
    json.dump(class_indices, f)

# --------------------------
# Split dataset
# --------------------------
train_size = int(0.7 * len(full_dataset))
val_size = int(0.15 * len(full_dataset))
test_size = len(full_dataset) - train_size - val_size
train_ds, val_ds, test_ds = random_split(full_dataset, [train_size, val_size, test_size])

# --------------------------
# Data loaders
# --------------------------
train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

# --------------------------
# Model setup
# --------------------------
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights)
model.fc = nn.Linear(model.fc.in_features, len(full_dataset.classes))

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.3)

# --------------------------
# Training loop with Early Stopping
# --------------------------
epochs = 10  # max epochs
best_val_acc = 0
patience = 2   # stop if no improvement for 2 epochs
wait = 0

for epoch in range(epochs):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    
    for inputs, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    train_acc = 100.0 * correct / total

    # Validation
    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            val_total += labels.size(0)
            val_correct += predicted.eq(labels).sum().item()
    val_acc = 100.0 * val_correct / val_total

    scheduler.step()
    print(f"Epoch [{epoch+1}/{epochs}] - Loss: {running_loss/len(train_loader):.4f} "
          f"- Train Acc: {train_acc:.2f}% - Val Acc: {val_acc:.2f}%")

    # Early stopping check
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        wait = 0
        torch.save(model.state_dict(), model_path)  # save best model
        print(f"✅ Saved best model at epoch {epoch+1} (Val Acc: {val_acc:.2f}%)")
    else:
        wait += 1
        if wait >= patience:
            print("⏹ Early stopping triggered")
            break

# --------------------------
# Test accuracy (using best saved model)
# --------------------------
model.load_state_dict(torch.load(model_path))  # reload best model
model.eval()
test_correct, test_total = 0, 0
with torch.no_grad():
    for inputs, labels in test_loader:
        outputs = model(inputs)
        _, predicted = outputs.max(1)
        test_total += labels.size(0)
        test_correct += predicted.eq(labels).sum().item()
test_acc = 100.0 * test_correct / test_total
print(f"✅ Final Test Accuracy: {test_acc:.2f}%")

print(f"✅ Best model saved to {model_path}")
