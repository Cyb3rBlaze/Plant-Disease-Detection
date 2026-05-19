from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from dataset import PlantDiseaseImageDataset, custom_collate
from model import PlantDiseaseModel

# -----------------------
# 1. Config
# -----------------------
data_dir = "/root/.cache/kagglehub/datasets/emmarex/plantdisease/versions/1/PlantVillage/"
batch_size = 128
num_epochs = 10
learning_rate = 1e-3
val_split = 0.2
seed = 42

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------
# 2. Dataset split
# -----------------------
dataset = PlantDiseaseImageDataset(data_dir)

val_size = int(len(dataset) * val_split)
train_size = len(dataset) - val_size

generator = torch.Generator().manual_seed(seed)

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=generator
)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    collate_fn=custom_collate,
    num_workers=8,              # try 4, 8, 12
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=4
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    collate_fn=custom_collate,
    num_workers=8,              # try 4, 8, 12
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=4
)

# -----------------------
# 3. Model
# -----------------------
model = PlantDiseaseModel()
model = model.to(device)

# -----------------------
# 4. Loss and optimizer
# -----------------------
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# -----------------------
# 5. Helper functions
# -----------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_X, batch_y in tqdm(loader):
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        logits = model(batch_X)
        loss = criterion(logits, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_size = batch_X.size(0)
        running_loss += loss.item() * batch_size

        predictions = torch.argmax(logits, dim=1)
        correct += (predictions == batch_y).sum().item()
        total += batch_size

    avg_loss = running_loss / total
    accuracy = correct / total

    return avg_loss, accuracy


def validate_one_epoch(model, loader, criterion, device):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_X, batch_y in tqdm(loader):
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            logits = model(batch_X)
            loss = criterion(logits, batch_y)

            batch_size = batch_X.size(0)
            running_loss += loss.item() * batch_size

            predictions = torch.argmax(logits, dim=1)
            correct += (predictions == batch_y).sum().item()
            total += batch_size

    avg_loss = running_loss / total
    accuracy = correct / total

    return avg_loss, accuracy

# -----------------------
# 6. Training loop
# -----------------------
best_val_accuracy = 0.0

for epoch in range(num_epochs):
    train_loss, train_acc = train_one_epoch(
        model,
        train_loader,
        criterion,
        optimizer,
        device
    )

    val_loss, val_acc = validate_one_epoch(
        model,
        val_loader,
        criterion,
        device
    )

    print(
        f"Epoch [{epoch + 1}/{num_epochs}] | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.4f}"
    )

    if val_acc > best_val_accuracy:
        best_val_accuracy = val_acc
        torch.save(model.state_dict(), "best_plant_disease_mobilenet.pth")
        print(f"Saved new best model with Val Acc: {best_val_accuracy:.4f}")