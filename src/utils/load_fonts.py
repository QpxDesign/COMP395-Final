import os
import random
from PIL import ImageFont

ROOT_DIR = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/fonts"


def format_font_name(fn):
    fn = fn.split("/")[-1]
    fn = fn.replace('.ttf', '')
    fn = fn.replace(' ', '')
    return fn


def load_fonts():
    font_paths = []
    for file in os.listdir(ROOT_DIR):
        path = ROOT_DIR+"/"+file
        if not os.path.isdir(path):
            continue
        sub = os.listdir(path)
        r = random.randint(0, 0)  # include all of fonts
        if r == 0:
            for f in sub:
                font_paths.append(path+"/"+f)
    fonts = []
    for font in font_paths:
        fonts.append(ImageFont.truetype(font, 200))
    return fonts
