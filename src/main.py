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
# Multi-thrded: 41.639sec for 1000 images = ~0.041639 sec per image

MODE = "random" # options: 'random'/'interval'
IMAGE_OUTPUT_DIR = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/snapshots/"

ALPHABET = list("ABCDEFHIJKLMNOPQRSTUVWXYZabcdefhijklmnopqrstuvwxyz")
NUM_SAMPLES = 10  # number of different angles captured per letter per font

if NUM_SAMPLES // 2 != NUM_SAMPLES / 2:
    raise Exception("NUM_SAMPLES must be even.")

FONT_RESOLUTION = 400
fonts = load_fonts.load_fonts(FONT_RESOLUTION)

TOTAL_ITERATIONS = len(ALPHABET)*len(fonts)*NUM_SAMPLES
PERCENT_COMPLETE = 0
count = 0

jobs = []

for font in fonts[0:1]:
    formatted_fontname = f"{font.getname()[0].replace(' ', '')}-{font.getname()[1]}"
    for letter in ALPHABET[0:1]:
        try:
            img = text_to_image.render_text(letter, font, FONT_RESOLUTION)
            img.save("tmp.png")
            img_np = np.ascontiguousarray(img)
        except KeyError:
            break
        for i in range(NUM_SAMPLES):
            angles = (0, 0, 0)
            if MODE == "random":
                angles = (random.randint(-180, 180), random.randint(-180, 180), random.randint(-180, 180))
            elif MODE == "interval":
                a, b, c = 0, 0, 0
                if i < NUM_SAMPLES / 2:
                    a = 180-(i*180/NUM_SAMPLES)
                else:

                a = (i+1) - 180 / 3

            output_name = f"{formatted_fontname}|{letter}|{(random_angles)}.png"
            jobs.append((output_name, img_np, random_angles))


def render_job(args):
    new_img = open3d_cam.camera(args[1], 2.5, args[2])
    cv2.imwrite(f"{IMAGE_OUTPUT_DIR}/{args[0]}.png", new_img)
    return


if __name__ == '__main__':
    with Pool(multiprocessing.cpu_count()) as p:
        p.map(render_job, jobs)
