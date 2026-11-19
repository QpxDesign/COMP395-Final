import os
import pandas as pd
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
from architectures.Sample_CNN import CNN

LABEL_FILE = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/labels.tsv"
IMG_DIR = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/snapshots/"
MODEL_OUT_DIR = "/Users/quinnpatwardhan/School/COMP 395/Final Project/models"
timestamp = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d_%I%M%p").lower()

MAX_WIDTH = 1920
MAX_HEIGHT = 1080
IMAGE_SIZE = 64  # size of images when they go into CNN


run = wandb.init(
    entity="qpatwardhan-occidental-college",   # your account
    project="Final Project",
    name=timestamp,
    group="baseline",
    config={"experiment": "linear_baseline"},
    mode=None,
    )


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

        gray = transforms.Grayscale()
        image = gray(image)

        image = TF.resize(image, [1080, 1920], interpolation=transforms.InterpolationMode.BILINEAR)

        h = TF.get_dimensions(image)[1]
        w = TF.get_dimensions(image)[2]

        # pad to square
        side_padding = 0
        top_padding = 0
        if h > w:  # pad sides to equal height
            side_padding = int((h-w) / 2)  # n
        elif w > h:
            top_padding = int((w-h) / 2)
        else:  # image is already square
            return image.float() / 255.0, label

        pad_transform = transforms.Pad((side_padding, top_padding))
        image = pad_transform(image)
        resize = transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))
        image = resize(image)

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
"""


device = 'mps'
model = CNN(num_classes, IMAGE_SIZE).to(device)
num_epochs = 15
learning_rate = 0.001
weight_decay = 0.01
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(), lr=learning_rate, weight_decay=weight_decay)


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
    # Log this epoch to wandb (skipped when no run is passed)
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
run.summary["final_loss"] = train_loss_list[-1]
