import random
from utils.load_fonts import load_fonts
from utils.filter_fonts import filter_fonts


ROOT_DIR = "./data/fonts"


def get_random_font(resolution):
    fonts = load_fonts(resolution)
    valid_font_names = []
    valid_fonts = []
    with open("./data/current_font_list.txt", "r") as f:
        valid_font_names = f.read().split("\n")

    for font in filter(filter_fonts, fonts):
        formatted_fontname = f"{font.getname()[0].replace(' ', '')}-{font.getname()[1]}"
        if formatted_fontname in valid_font_names:
            valid_fonts.append(font)
    return random.choice(valid_fonts)
