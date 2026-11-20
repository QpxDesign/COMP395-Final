import utils.load_fonts as load_fonts
import utils.text_to_image as text_to_image
import utils.open3d_cam as open3d_cam
from utils.resize_image import resize_image
import random
import numpy as np
from multiprocessing import Pool
import cv2
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from utils.open3d_cam import initialize_worker

# Single-threaded: 4.969 total for 10 images = ~0.49 sec per image
# Multi-threaded: 41.639sec for 1000 images = ~0.041639 sec per image


MODE = "random"  # options: 'random'/'interval'
IMAGE_OUTPUT_DIR = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/tests/"
ALPHABET = list("ABCDEFHIJKLMNOPQRSTUVWXYZabcdefhijklmnopqrstuvwxyz")
NUM_SAMPLES = 5  # number of different angles captured per letter per font

FONT_RESOLUTION = 400
OUTPUT_RESOLUTION = 128
fonts = load_fonts.load_fonts(FONT_RESOLUTION)

jobs = []


def filter_fonts(font):
    valid_fonts = ['AguDisplay-Uzo', 'AlbertSans-Italic', 'AlegreyaSans-Black', 'Aleo-Italic', 'AntonSC-Regular', 'Arvo-Bold', 'AsapSharp-Italic', 'BIZUDPGothic-Bold', 'BacasimeAntique-Regular', 'Bahiana-Regular', 'Baloo2-Regular', 'BarlowCondensed-Bold', 'BaskervvilleSC-Regular', 'BeauRivage-Regular', 'BriemHand-Thin', 'Catamaran-Thin', 'ChakraPetch-Italic', 'Coda-ExtraBold', 'CrimsonText-SemiBold Italic', 'DeliusUnicase-Bold', 'Dongle-Regular', 'Dorsa-Regular', 'EncodeSansExpanded-Black', 'Epilogue-Italic', 'FiraSansCondensed-Medium Italic', 'FrancoisOne-Regular', 'GasoekOne-Regular', 'Genos-Thin', 'GoblinOne-Regular', 'Gorditas-Regular', 'GothicA1-ExtraBold', 'HinaMincho-Regular', 'HindColombo-SemiBold', 'HindKochi-SemiBold', 'IBMPlexSerif-SemiBold', 'IosevkaCharon-Light', 'Itim-Regular', 'Kablammo-Regular', 'Kanchenjunga-Medium', 'Kedebideri-Black', 'KellySlab-Regular', 'Khand-SemiBold', 'KleeOne-Regular', 'Krub-ExtraLight Italic', 'LisuBosa-ExtraLight Italic', 'MPLUS1-Thin', 'Monofett-Regular', 'MsMadi-Regular', 'Mukta-SemiBold', 'Nosifer-Regular', 'NotoNaskhArabic-Regular', 'NotoSansGrantha-Regular', 'NotoSansHebrew-Thin', 'NotoSansKannada-Regular', 'NotoSansLepcha-Regular', 'NotoSansPalmyrene-Regular', 'NotoSansPauCinHau-Regular', 'NotoSansShavian-Regular', 'NotoSerif-Italic', 'NotoSerifMyanmar-Light', 'Oswald-Regular', 'PTSansNarrow-Bold', 'Pavanam-Regular', 'Playfair-5pt SemiExpanded Light', 'PlaywriteAT-Regular', 'PlaywriteAUTASGuides-Regular', 'PlaywriteHR-Regular', 'Poppins-ExtraLight', 'Prompt-Bold', 'Prompt-Light', 'Prompt-SemiBold Italic', 'Puritan-Regular', 'RedactedScript-Light', 'Rokkitt-SemiBold', 'Sacramento-Regular', 'SairaExtraCondensed-Light', 'SansationLight-Light', 'Sarabun-ExtraBold Italic', 'SedanSC-Regular', 'Sekuya-Regular', 'Shizuru-Regular', 'SignikaNegativeSC-SemiBold', 'SixtyfourConvergence-Regular', 'Slabo13px-Regular', 'Slabo27px-Regular', 'SpecialGothicCondensedOne-Regular', 'Spectral-Italic', 'TASAOrbiter-Regular', 'Taviraj-Bold Italic', 'Tomorrow-ExtraBold Italic', 'Tomorrow-SemiBold Italic', 'Tomorrow-Thin', 'Tourney-Thin Italic', 'Trirong-Black', 'VinaSans-Regular', 'Volkhov-Bold', 'WixMadeforText-ExtraBold', 'WixMadeforText-Regular', 'Yantramanav-Thin', 'YuseiMagic-Regular']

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

        interval = 60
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
    img = open3d_cam.camera(args[1], 2.5, args[2])
    new_img = resize_image(img, (OUTPUT_RESOLUTION, OUTPUT_RESOLUTION))
    cv2.imwrite(f"{IMAGE_OUTPUT_DIR}/{args[0]}", new_img)
    return


if __name__ == '__main__':
    num_workers = 5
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
