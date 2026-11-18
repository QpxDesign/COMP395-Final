import os
import random
import shutil

ROOT_DIR = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/fonts"
OUT_DIR = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/filtered_fonts/"

for file in os.listdir(ROOT_DIR):
    path = ROOT_DIR+"/"+file
    if not os.path.isdir(path):
        continue
    sub = os.listdir(path)
    r = random.randint(0, 10)
    if r == 0:
        shutil.copytree(path, OUT_DIR+file)
