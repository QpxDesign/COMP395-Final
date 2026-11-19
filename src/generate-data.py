import utils.load_fonts as load_fonts
import utils.text_to_image as text_to_image
import utils.open3d_cam as open3d_cam
import random
import numpy as np
import open3d as o3d
from multiprocessing import Pool
import multiprocessing
import cv2
# Single-threaded: 4.969 total for 10 images = ~0.49 sec per image
# Multi-threaded: 41.639sec for 1000 images = ~0.041639 sec per image


MODE = "random" # options: 'random'/'interval'
IMAGE_OUTPUT_DIR = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/tests/"
ALPHABET = list("ABCDEFHIJKLMNOPQRSTUVWXYZabcdefhijklmnopqrstuvwxyz")
NUM_SAMPLES = 3  # number of different angles captured per letter per font

FONT_RESOLUTION = 400
fonts = load_fonts.load_fonts(FONT_RESOLUTION)

TOTAL_ITERATIONS = len(ALPHABET)*len(fonts)*NUM_SAMPLES
PERCENT_COMPLETE = 0
count = 0

jobs = []

def filter_fonts(font):
    valid_fonts = ["Amaranth-Regular", "CrimsonText-SemiBold", "Fondamento-Italic", "Grenze-Regular", "IBMPlexSansArabic-Medium", "Livvic-Black Italic", "NewsCycle-Bold", "SairaSemiCondensed-Medium", "ScheherazadeNew-Bold", "SonsieOne-Regular"]
    formatted_fontname = f"{font.getname()[0].replace(' ', '')}-{font.getname()[1]}"
    return formatted_fontname in valid_fonts

#  random.sample(fonts, 10)
for font in filter(filter_fonts, fonts):
    formatted_fontname = f"{font.getname()[0].replace(' ', '')}-{font.getname()[1]}"
    for letter in ALPHABET[0:1]:
        try:
            img = text_to_image.render_text(letter, font, FONT_RESOLUTION)
            img_np = np.ascontiguousarray(img)
        except KeyError:
            print("key error")
            break

        interval = 10
        if MODE == "random":
            for i in range(NUM_SAMPLES):
                angles = (random.randint(-interval, interval), random.randint(-interval, interval)) # azimuth, elevation
                output_name = f"{formatted_fontname}|{letter}|{(angles)}.png"
                jobs.append((output_name, img_np, angles))
        if MODE == "interval":
            c = int(NUM_SAMPLES ** (1/2))
            for r_1 in range(c):
                azimuth = r_1/(c-1) * (interval*2) - interval
                for r_2 in range(c):
                    elevation = r_2/(c-1) * (interval*2) - interval
                    angles = (azimuth, elevation)
                    output_name = f"{formatted_fontname}|{letter}|{(angles)}.png"
                    jobs.append((output_name, img_np, angles))


def render_job(args):
    new_img = open3d_cam.camera(args[1], 2.5, args[2])
    cv2.imwrite(f"{IMAGE_OUTPUT_DIR}/{args[0]}", new_img)
    return


if __name__ == '__main__':
    ctx = multiprocessing.get_context("spawn")
    for job in jobs:
        render_job(job)
