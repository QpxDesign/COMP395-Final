import os
import pandas as pd
import torchvision
from torchvision.io import decode_image
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from sklearn.model_selection import train_test_split
from utils.evaluate_model import evaluate_model
from datetime import datetime
from zoneinfo import ZoneInfo
import wandb
import numpy as np
from architectures.Sample_CNN import CNN
from architectures.Vision_Transformer import Vision_Transformer
from utils.visualize_cls_attention import visualize_cls_attention
from utils.visualize_cnn_attention import visualize_cnn_attention
from PIL import Image


LABEL_FILE = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/labels.tsv"
IMG_DIR = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/snapshots/"
MODEL_OUT_DIR = "/Users/quinnpatwardhan/School/COMP 395/Final Project/models"
DATASET_DESCRIPTION = "100 (interval=60) images each of 100 fonts"
timestamp = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d_%I%M%p").lower()
IMAGE_SIZE = 64


def accuracy(y_true, y_pred):
    """Compute classification accuracy."""
    y_true = torch.as_tensor(y_true)
    y_pred = torch.as_tensor(y_pred)

    return (y_true == y_pred).float().mean().item()

# src: https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html
class LetterFontDataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform=None, target_transform=None):
        self.img_labels = pd.read_csv(annotations_file, sep='\t')

        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform
        self.classes = sorted(self.img_labels.iloc[:, 1].unique())
        print("Number of font classes:", len(self.classes))
        print("First 10 classes:", self.classes[:10])

        self.class_to_idx = {
            font: idx for idx, font in enumerate(self.classes)
        }

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_labels.iloc[idx, 0])
        image = decode_image(img_path)
        label = self.class_to_idx[self.img_labels.iloc[idx, 1]]
        transform = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
        image = transform(image)
        image = image.float() / 255.0

        return image, label


dataset = LetterFontDataset(LABEL_FILE, IMG_DIR)
train_indices, test_indices = train_test_split(
    range(len(dataset)),
    test_size=0.2,
    random_state=42,
    stratify=dataset.img_labels.iloc[:, 1]
)

# Create subsets
training_data = Subset(dataset, train_indices)
test_data = Subset(dataset, test_indices)


# Split dataset indices (80% training, 20% testing)
train_dataloader = DataLoader(
    training_data,
    batch_size=128,
    shuffle=True
)

test_dataloader = DataLoader(
    test_data,
    batch_size=128,
    shuffle=False
)

train_dataloader = DataLoader(training_data, batch_size=64, shuffle=True)
test_dataloader = DataLoader(test_data, batch_size=64, shuffle=True)
num_classes = len(dataset.classes)

# Visualize Images
"""
dataiter = iter(train_dataloader)
images, labels = next(dataiter)
plt.imshow(np.transpose(torchvision.utils.make_grid(
    images[:25], normalize=True, padding=1, nrow=5).numpy(), (1, 2, 0)))
plt.axis('off')
plt.show()
assert "hello" == "goodbye"
"""

kernel_size = 3
device = 'mps'
model = CNN(num_classes, IMAGE_SIZE, kernel_size).to(device)

print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")


num_epochs = 30
learning_rate = 0.0001
weight_decay = 0.01
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(), lr=learning_rate, weight_decay=weight_decay)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=num_epochs
)

run = wandb.init(
    entity="qpatwardhan-occidental-college",   # your account
    project="Final Project",
    name=timestamp,
    group="baseline",
    config={"num_epochs": num_epochs,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "optimizer": "Adam",
            "loss": "CrossEntropyLoss",
            "scheduler": "CosineAnnealingLR",
            "model": "Sample_CNN",
            "image_size": IMAGE_SIZE,
            "dataset": DATASET_DESCRIPTION,
            "classes": dataset.classes,
            "kernel_size": kernel_size,
            "notes": ""},
    mode=None,
    )


train_loss_list = []
for epoch in range(num_epochs):
    print(f'Epoch {epoch+1}/{num_epochs}:', end=' ')
    train_loss = 0
    model.train()
    for images, labels in train_dataloader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    train_loss_list.append(train_loss / len(train_dataloader))
    print(f"Training loss = {train_loss_list[-1]}")
    avg_loss = train_loss / len(train_dataloader)
    if run is not None:
        model.eval()
        with torch.no_grad():
            train_preds = []
            train_labels = []

            for images, labels in train_dataloader:
                images = images.to(device)
                outputs = model(images)
                train_preds.extend(outputs.argmax(dim=1).cpu().tolist())
                train_labels.extend(labels.tolist())

            train_acc = accuracy(train_labels, train_preds)

            metrics = {
                "train/loss": avg_loss,
                "train/acc": train_acc,
            }

            if test_dataloader is not None:
                val_loss = 0
                val_preds = []
                val_labels = []

                for images, labels in test_dataloader:
                    images = images.to(device)
                    labels = labels.to(device)

                    outputs = model(images)
                    loss = criterion(outputs, labels)

                    val_loss += loss.item()
                    val_preds.extend(outputs.argmax(dim=1).cpu().tolist())
                    val_labels.extend(labels.cpu().tolist())

                metrics["val/loss"] = val_loss / len(val_labels)
                metrics["val/acc"] = accuracy(val_labels, val_preds)

        run.log(metrics, step=epoch)

torch.save(model, f"{MODEL_OUT_DIR}/{timestamp}.pt")


a = evaluate_model(model, test_dataloader, criterion, device)
run.summary["train_acc"] = train_acc
run.summary["val_acc"] = a[1]
run.summary["train_val_gap"] = train_acc - a[1]

img = Image.open("/Users/quinnpatwardhan/School/COMP 395/Final Project/data/tests/Nosifer-Regular|A|(2, 40).png").convert("L")
img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
image_tensor = transforms.ToTensor()(img).unsqueeze(0).to("mps")

predicted_class, probabilities = visualize_cnn_attention(
    model=model,
    img=img,
    image_tensor=image_tensor,
    class_names=dataset.classes
)

print("Predicted font:", dataset.classes[predicted_class])
