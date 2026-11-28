from utils.load_fonts import load_fonts
from utils.text_to_image import render_text
from utils.open3d_cam import camera
from utils.resize_image import resize_image
import random
import numpy as np
import cv2
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from utils.open3d_cam import initialize_worker
from utils.filter_fonts import filter_fonts
import os
from sys import platform

# Single-threaded: 4.969 total for 10 images = ~0.49 sec per image
# Multi-threaded: 41.639sec for 1000 images = ~0.041639 sec per image

if platform == "linux" or platform == "linux2":
    os.environ["VK_DRIVER_FILES"] = "/usr/share/vulkan/icd.d/lvp_icd.json"
    os.environ["EGL_PLATFORM"] = "surfaceless"


MODE = "random"  # options: 'random'/'interval'
IMAGE_OUTPUT_DIR = "./data/snapshots"
# ALPHABET = list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
# ALPHABET = ALPHABET[0:3]
ALPHABET = ["g", "G"]
NUM_SAMPLES = 200  # number of different angles captured per letter per font
interval = 75

FONT_RESOLUTION = 400
OUTPUT_RESOLUTION = 128
fonts = load_fonts(FONT_RESOLUTION)


jobs = []

# make directories for each letter
for letter in ALPHABET:
    try:
        if letter.islower():
            os.makedirs(f"{IMAGE_OUTPUT_DIR}/lower_{letter}")
        else:
            os.makedirs(f"{IMAGE_OUTPUT_DIR}/upper_{letter}")
    except:
        continue

for font in filter(filter_fonts, fonts):
    formatted_fontname = f"{font.getname()[0].replace(' ', '')}-{font.getname()[1]}"
    for letter in ALPHABET:
        try:
            img = render_text(letter, font, FONT_RESOLUTION)
            img_np = np.ascontiguousarray(img)
        except KeyError:
            print("key error")
            break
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
    try:
        letter = args[0].split("|")[1]
        img = camera(args[1], 2.5, args[2])
        new_img = resize_image(img, (OUTPUT_RESOLUTION, OUTPUT_RESOLUTION))
        if letter.islower():
            cv2.imwrite(f"{IMAGE_OUTPUT_DIR}/lower_{letter}/{args[0]}", new_img)
        else:
            cv2.imwrite(f"{IMAGE_OUTPUT_DIR}/upper_{letter}/{args[0]}", new_img)
        return
    except:
        print("Error rendering job")
        return


if __name__ == '__main__':
    num_workers = 8
    with ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=mp.get_context("spawn"),
        initializer=initialize_worker
    ) as executor:

        results = list(executor.map(
            render_job,
            jobs,
            chunksize=1
        ))
