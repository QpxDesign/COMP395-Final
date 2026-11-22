def filter_fonts(font):
    with open("/Users/quinnpatwardhan/School/COMP 395/Final Project/data/current_font_list.txt", "r") as file:
        valid_fonts = file.read().split("\n")
        formatted_fontname = f"{font.getname()[0].replace(' ', '')}-{font.getname()[1]}"
        return formatted_fontname in valid_fonts
