import os
import random
import shutil

ROOT_DIR = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/filtered_fonts"

count = 0

for file in os.listdir(ROOT_DIR):
    path = ROOT_DIR+"/"+file
    if not os.path.isdir(path):
        continue
    sub = os.listdir(path)
    for f in sub:
        if not f.split(".")[-1] == "ttf":
            continue
        count += 1

print(count)
