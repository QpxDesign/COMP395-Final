import torch
from PIL import Image
from torchvision import transforms
import pandas as pd


LABEL_FILE = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/labels.tsv"
device = 'mps'
MODEL_PATH = "/Users/quinnpatwardhan/School/COMP 395/Final Project/models/2026-11-19_0818pm.pt"

img_labels = pd.read_csv(LABEL_FILE, sep='\t')
classes = sorted(img_labels.iloc[:, 1].unique())
class_to_idx = {
    font: idx for idx, font in enumerate(classes)
}


def predict_image(model_path, image_path, IMAGE_SIZE):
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
