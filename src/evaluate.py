import torch
from PIL import Image
from torchvision import transforms
import os
import pandas as pd
import sys

LABEL_FILE = "./data/labels.tsv"
if torch.cuda.is_available():
    device = torch.device("cuda")      #
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

# ALPHABET = list("ABCDEFHIJKLMNOPQRSTUVWXYZabcdefhijklmnopqrstuvwxyz")
ALPHABET = list("abcdefhijklmnopqrstuvwxyz")


def predict_image(class_to_idx, model_path, image_path, IMAGE_SIZE, n=5):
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

        top_probabilities, top_classes = torch.topk(
            probabilities[0],
            k=min(n, probabilities.shape[1])
        )

    return [
        (class_idx.item(), confidence.item())
        for class_idx, confidence in zip(top_classes, top_probabilities)
    ]

def evaluate_set(label_file_path, dataset, image_size, model_path, print_results, top_n=1):
    img_labels = pd.read_csv(label_file_path, sep='\t')
    classes = sorted(img_labels.iloc[:, 1].unique())
    class_to_idx = {
        font: idx for idx, font in enumerate(classes)
    }
    count_correct = 0
    total = 0

    TEST_DIR = f"./data/{dataset}"

    for file in os.listdir(TEST_DIR):
        if file.split(".")[-1] != 'png':
            continue
        total += 1
        path = os.path.join(TEST_DIR, file)
        a = predict_image(class_to_idx, model_path, path, image_size)
        formatted = file.split("|")[0]
        formatted = formatted.split("_")[0]

        correct = False

        for i in range(len(a)):
            class_id = a[i][0]
            confidence = a[i][1]
            if i >= top_n:
                break
            if classes[class_id] == formatted:
                count_correct += 1
                correct = True
                break
        if print_results is True and not correct:
            print("Predicted: " + classes[a[0][0]])
            print("Actual: " + file)
            print("----------------")
    accuracy = count_correct / total * 100
    if print_results:
        print(f"Percent Correct: {accuracy}")
    return accuracy

results = {}
if __name__ == '__main__':
    if len(sys.argv) != 3 and len(sys.argv) != 4:
        raise Exception("Invalid Arguments Provided. Need to supply image_size and model_path")

    top_n = 1
    if len(sys.argv) == 4:
        top_n = int(sys.argv[3])

    IMAGE_SIZE = int(sys.argv[1])
    model_name = sys.argv[2]

    for l in ALPHABET:
        if l.islower():
            letter = f"lower_{l}"
            model_path = f"./models/{model_name}_{l}.pt"
            r = evaluate_set(f"./data/labels/{letter}.tsv", f"validation/{letter}", IMAGE_SIZE, model_path, False, top_n)
            results[l] = r
        else:
            letter = f"upper_{l}"
            model_path = f"./models/{model_name}_{l}.pt"
            r = evaluate_set(f"./data/labels/{letter}.tsv", f"validation/{letter}", IMAGE_SIZE, model_path, False, top_n)
            results[l] = r

    print(results)
