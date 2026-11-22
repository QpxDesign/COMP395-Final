from utils.predict_image import predict_image

LABEL_FILE = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/labels.tsv"
device = 'mps'
MODEL_PATH = "/Users/quinnpatwardhan/School/COMP 395/Final Project/models/2026-11-19_0818pm.pt"
IMAGE_PATH = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/validation/1.png"
IMAGE_SIZE = 64

a = predict_image(MODEL_PATH, IMAGE_PATH)
print(a)
print(classes[a[0]])
