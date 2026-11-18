import os
from PIL import Image

ROOT_DIR = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/snapshots/"
OUT = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/labels.tsv"
tsv_data = ""

for file in os.listdir(ROOT_DIR):
    if file.split(".")[-1] != "png":
        print("Invalid file: " + file)
        continue
    name = file.split(".png")[0]
    name_fields = name.split("|")
    if len(name_fields) != 3:
        print("Invalid file: " + file)
        continue
    # get image size
    path = os.path.join(ROOT_DIR, file)
    im = Image.open(path)
    size = im.size
    row = f"{file}\t{name_fields[0]}\t{name_fields[1]}\t{name_fields[2]}\t{size[0]}\t{size[1]}\n"
    tsv_data += row

with open(OUT, "w") as handler:
    handler.write(tsv_data)
