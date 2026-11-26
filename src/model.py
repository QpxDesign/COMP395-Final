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
from evaluate import evaluate_set


# ALPHABET = ["A", "B", "C"]
ALPHABET = list("ABCDEFHIJKLMNOPQRSTUVWXYZ")
IMG_DIR = "./data/snapshots"
MODEL_OUT_DIR = "./models"
DATASET_DESCRIPTION = "200 (interval=75) images each of 100 fonts"
NOTES = ""
timestamp = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d_%I%M%p").lower()
IMAGE_SIZE = 64
BATCH_SIZE = 64
num_epochs = 30
learning_rate = 0.0006
weight_decay = 0.001
kernel_size = 5

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print(device)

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


for letter in ALPHABET:
    label_file_path = f""
    d = ""
    if letter.islower():
        label_file_path = f"./data/labels/lower_{letter}.tsv"
        d = f"{IMG_DIR}/lower_{letter}/"
    else:
        d = f"{IMG_DIR}/upper_{letter}/"
        label_file_path = f"./data/labels/upper_{letter}.tsv"
    dataset = LetterFontDataset(label_file_path, d)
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
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_dataloader = DataLoader(
        test_data,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    train_dataloader = DataLoader(training_data, batch_size=BATCH_SIZE, shuffle=True)
    test_dataloader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=True)
    num_classes = len(dataset.classes)

    model = CNN(num_classes, IMAGE_SIZE, kernel_size).to(device)

    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")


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
        name=timestamp + "_" + letter,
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
                "batch_size": BATCH_SIZE,
                "letter": letter,
                "notes": NOTES},
        mode=None,
        )
    train_loss_list = []

    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}:", end=" ")
        model.train()
        train_loss = torch.zeros((), device=device)
        train_correct = torch.zeros((), device=device)
        train_total = 0
        for images, labels in train_dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Accumulate metrics on GPU
            train_loss += loss.detach()
            train_correct += (outputs.argmax(dim=1) == labels).sum()
            train_total += labels.size(0)

        # Transfer metrics to CPU once per epoch
        avg_loss = (train_loss / len(train_dataloader)).item()
        train_acc = (train_correct / train_total).item()

        train_loss_list.append(avg_loss)

        print(f"Training loss = {avg_loss:.4f}, Training accuracy = {train_acc:.4f}")

        if run is not None:
            metrics = {
                "train/loss": avg_loss,
                "train/acc": train_acc,
            }

            if test_dataloader is not None:
                model.eval()

                val_loss = torch.zeros((), device=device)
                val_correct = torch.zeros((), device=device)
                val_total = 0

                with torch.no_grad():
                    for images, labels in test_dataloader:
                        images = images.to(device)
                        labels = labels.to(device)

                        outputs = model(images)
                        loss = criterion(outputs, labels)

                        val_loss += loss.detach()
                        val_correct += (outputs.argmax(dim=1) == labels).sum()
                        val_total += labels.size(0)

                # Transfer validation metrics to CPU once
                val_avg_loss = (val_loss / len(test_dataloader)).item()
                val_acc = (val_correct / val_total).item()

                metrics["val/loss"] = val_avg_loss
                metrics["val/acc"] = val_acc

        run.log(metrics)
    path = f"{MODEL_OUT_DIR}/{timestamp}_{letter}.pt"
    torch.save(model, path)

    """
    validation_accuracy = 0.0
    if letter.islower():
        validation_accuracy = evaluate_set(label_file_path, f'validation/lower_{letter}', IMAGE_SIZE, path, False)
    else:
        validation_accuracy = evaluate_set(label_file_path, f'validation/upper_{letter}', IMAGE_SIZE, path, False)

    print("irl_validation_accuracy: " + str(validation_accuracy))
    """
    a = evaluate_model(model, test_dataloader, criterion, device)
    run.summary["train_acc"] = train_acc
    run.summary["val_acc"] = a[1]
    run.summary["train_val_gap"] = train_acc - a[1]
    # run.summary["irl_validation_accuracy"] = validation_accuracy
    run.finish()
