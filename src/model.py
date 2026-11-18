import os
import pandas as pd
from torchvision.io import decode_image
from torch.utils.data import DataLoader
import torch
from torch.utils.data import Dataset
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import torch.optim as optim

LABEL_FILE = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/labels.tsv"
IMG_DIR = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/snapshots/"

MAX_WIDTH = 1920
MAX_HEIGHT = 1080

import torch.nn as nn
import torch.nn.functional as F


# POC, from https://docs.pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)  # flatten all dimensions except batch
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# src: https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html
class LetterFontDataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform=None, target_transform=None):
        self.img_labels = pd.read_csv(annotations_file, sep='\t')
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_labels.iloc[idx, 0])
        image = decode_image(img_path)

        gray = transforms.Grayscale()
        image = gray(image)

        image = TF.resize(image, [1080, 1920], interpolation=transforms.InterpolationMode.BILINEAR)

        h = TF.get_dimensions(image)[1]
        w = TF.get_dimensions(image)[2]

        # calc side padding
        side_padding = int((MAX_WIDTH-w) / 2)
        top_padding = int((MAX_HEIGHT-h) / 2)

        transform = transforms.Pad((side_padding, top_padding))
        resize = transforms.Resize((MAX_HEIGHT, MAX_WIDTH))
        image = transform(image)
        image = resize(image)

        label = self.img_labels.iloc[idx, 1]
        return image, label


training_data = LetterFontDataset(
    LABEL_FILE,  # annotations_file
    IMG_DIR
)
# TODO: train/test split
test_data = LetterFontDataset(
    LABEL_FILE,  # annotations_file
    IMG_DIR
)

train_dataloader = DataLoader(training_data, batch_size=64, shuffle=True)
test_dataloader = DataLoader(test_data, batch_size=64, shuffle=True)

net = Net()

criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)

for epoch in range(2):  # loop over the dataset multiple times

    running_loss = 0.0
    for i, data in enumerate(train_dataloader, 0):
        # get the inputs; data is a list of [inputs, labels]
        inputs, labels = data

        # zero the parameter gradients
        optimizer.zero_grad()

        # forward + backward + optimize
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        # print statistics
        running_loss += loss.item()
        if i % 2000 == 1999:    # print every 2000 mini-batches
            print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 2000:.3f}')
            running_loss = 0.0

print('Finished Training')



# Display image and label.
# train_features, train_labels = next(iter(train_dataloader))
# img = train_features[0].squeeze()
# label = train_labels[0]
# plt.imshow(train_features[0].permute(1, 2, 0), cmap="gray")
# plt.show()
# print(f"Label: {label}")
