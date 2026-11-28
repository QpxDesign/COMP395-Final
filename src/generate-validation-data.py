from datasets import load_dataset
import cv2
import numpy as np
from utils.load_fonts import load_fonts
from utils.text_to_image import render_text
from utils.get_random_font import get_random_font
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from utils.resize_image import resize_image
import random
import os

FONT_RESOLUTION = 400
fonts = load_fonts(FONT_RESOLUTION)
ALPHABET = list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")

OUT = "./data/validation"
if not os.path.isdir(OUT):
    os.makedirs(OUT)


NUM_IMAGES_PER_LETTER = 100
# Another approach might be to just extract bounds/the perspective warp itself
# and then feed that in my camera, but this seems more complete / direct

# make directories for each letter
for letter in ALPHABET:
    try:
        if letter.islower():
            os.makedirs(f"{OUT}/lower_{letter}")
        else:
            os.makedirs(f"{OUT}/upper_{letter}")
    except:
        continue

# TODO: resize/pad to square
def crop_letter(image):
    # 1. Detect green background
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    green_mask = cv2.inRange(
        hsv,
        np.array([45, 150, 100]),
        np.array([85, 255, 255])
    )

    # Find largest green contour
    contours, _ = cv2.findContours(
        green_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    green_contour = max(contours, key=cv2.contourArea)

    # Bounding box of green region
    x, y, w, h = cv2.boundingRect(green_contour)
    roi = image[y:y+h, x:x+w]

    # 2. Isolate white pixels (the letter)
    roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    white_mask = cv2.inRange(
        roi_hsv,
        np.array([0, 0, 150]),
        np.array([180, 100, 255])
    )

    # 3. Find connected components
    num_labels, labels, stats, centroids = \
        cv2.connectedComponentsWithStats(white_mask, 8)

    if num_labels <= 1:
        return None

    # Ignore background and select largest component
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])

    lx, ly, lw, lh, area = stats[largest]

    # 4. Crop original image to the letter's bounding box
    cropped = roi[ly:ly+lh, lx:lx+lw]

    return cropped


def render_job(props):
    sample_img = props[0]
    sample_panels = props[1]
    sample_name = props[2]
    h = props[3]
    w = props[4]
    letter = props[5]

    font = get_random_font(FONT_RESOLUTION)
    formatted_fontname = f"{font.getname()[0].replace(' ', '')}-{font.getname()[1]}"
    OUTPUT_RESOLUTION = 128
    font_img = render_text(letter, font, FONT_RESOLUTION)
    font_img_cv2 = cv2.cvtColor(np.array(font_img), cv2.COLOR_RGB2BGR)
    font_img_cv2 = cv2.copyMakeBorder(
        src=font_img_cv2,
        top=50,
        bottom=50,
        left=50,
        right=50,
        borderType=cv2.BORDER_CONSTANT,
        value=[0, 0, 0]
    )

    font_img_cv2[np.all(font_img_cv2 == (0, 0, 0), axis=-1)] = (0, 254, 0)
    background = cv2.cvtColor(np.array(sample_img), cv2.COLOR_RGB2BGR)
    try:
        dst = np.float32(sample_panels[0]['corners'])
    except:
        return

    src = np.float32([
        [0, 0],
        [w, 0],
        [w, h],
        [0, h]
    ])
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(
        font_img_cv2, H,
        (background.shape[1], background.shape[0])
    )

    mask = np.zeros(background.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst.astype(np.int32), 255)
    background[mask == 255] = warped[mask == 255]
    cropped = crop_letter(background)
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    _, out = cv2.threshold(gray, 254, 255, cv2.THRESH_BINARY)

    resized = resize_image(out, (OUTPUT_RESOLUTION, OUTPUT_RESOLUTION))

    if letter.islower():
        cv2.imwrite(f"{OUT}/lower_{letter}/{formatted_fontname}_{sample_name}.png", resized)
    else:
        cv2.imwrite(f"{OUT}/upper_{letter}/{formatted_fontname}_{sample_name}.png", resized)


def create_jobs_from_dataset(ds):
    jobs = []
    filtered_images = []

    for s in ds:
        if 'panels' not in s or len(s['panels']) == 0:
            continue
        if 'image' not in s:
            continue
        filtered_images.append(s)

    for letter in ALPHABET:
        elements = random.sample(filtered_images, NUM_IMAGES_PER_LETTER)
        for element in elements:
            h = element['height']
            w = element['width']
            n = element['mask_path'].split("/")[-1].replace(".png", "")
            a = (element['image'], element['panels'], n, h, w, letter)
            jobs.append(a)
    return jobs


if __name__ == '__main__':
    jobs = []
    index = 0
    ds = load_dataset("vogloblinsky/addart-billboards")
    jobs = create_jobs_from_dataset(ds['train'])
    print(len(jobs))

    num_workers = 15
    with ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=mp.get_context("spawn"),
    ) as executor:

        results = list(executor.map(
            render_job,
            jobs,
            chunksize=1
        ))
