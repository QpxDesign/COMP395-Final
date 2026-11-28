import os
from PIL import ImageFont

dir_to_filter = "./data/fonts"
with open("./data/current_font_list.txt", "r") as file:
    valid_fonts = file.read().split("\n")
    fonts_to_delete = []
    for font in os.listdir(dir_to_filter):
        if font.split('.')[-1] != "ttf":
            continue
        try:
            loaded_font = ImageFont.truetype(f"{dir_to_filter}/{font}", 100)
        except:
            continue
        f = f"{loaded_font.getname()[0].replace(' ', '')}-{loaded_font.getname()[1]}"
        if f not in valid_fonts:
            fonts_to_delete.append(font)
    for font in fonts_to_delete:
        os.remove(f"{dir_to_filter}/{font}")
