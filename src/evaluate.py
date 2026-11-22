import torch
from PIL import Image
from torchvision import transforms
import os
import pandas as pd
import sys

if len(sys.argv) != 2 or not (sys.argv[1] == "test" or sys.argv[1] == "validation"):
    raise Exception("Invalid arguments provided (must use either 'test' or 'validation')")

mode = sys.argv[1]

LABEL_FILE = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/labels.tsv"
device = 'mps'
MODEL_PATH = "/Users/quinnpatwardhan/School/COMP 395/Final Project/models/2026-11-22_1247pm.pt"
TEST_DIR = f"/Users/quinnpatwardhan/School/COMP 395/Final Project/data/{mode}"
IMAGE_SIZE = 48


img_labels = pd.read_csv(LABEL_FILE, sep='\t')
classes = sorted(img_labels.iloc[:, 1].unique())
class_to_idx = {
    font: idx for idx, font in enumerate(classes)
}


def predict_image(model_path, image_path):
    model = torch.load(model_path, map_location=device, weights_only=False)
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)

        predicted_class = outputs.argmax(dim=1).item()
        confidence = probabilities[0, predicted_class].item()

    return predicted_class, confidence


count_correct = 0
total = 0

for file in os.listdir(TEST_DIR):
    if file.split(".")[-1] != 'png':
        continue
    total += 1
    path = os.path.join(TEST_DIR, file)
    a = predict_image(MODEL_PATH, path)
    formatted = file.split("|")[0]
    formatted = formatted.split("_")[0]

    if classes[a[0]] == formatted:
        count_correct += 1
    else:
        print("Predicted: " + classes[a[0]])
        print("Actual: " + file)
        print("----------------")


print("Test Set Accuracy: " + str(count_correct / total * 100) + "%")
#
#print(a)
