import os
import random

ROOT_DIR = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/fonts"

fonts = []

for file in os.listdir(ROOT_DIR):
    path = ROOT_DIR+"/"+file
    if not os.path.isdir(path):
        continue
    sub = os.listdir(path)
    r = random.randint(0, 0)  # include ~10% of scripts
    if r == 0:
        fonts += sub

ALPHABET_SIZE = 26*2
AVERAGE_SCALED_SIZE_BYTES = 1200
NUMBER_SAMPLES = 20


s = (len(fonts) * ALPHABET_SIZE * AVERAGE_SCALED_SIZE_BYTES * NUMBER_SAMPLES)
print(s / 1e+9)
# 195312 total fonts * 26 total characters, both upper and lower case (*2), = 10,156,224
# 10,156,224 * 1,324 (size of original output image in bytes) = 13,446,840,576 bytes = ~12.52 GB
