import utils.load_fonts as load_fonts
import utils.text_to_image as text_to_image
import utils.open3d_cam as ooen3d_cam

IMAGE_OUTPUT_DIR = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/snapshots/"

ALPHABET=list("ABCDEFHIJKLMNOPQRSTUVWXYZabcdefhijklmnopqrstuvwxyz")
NUM_SAMPLES = 10  # number of different angles captured per letter per font

fonts = load_fonts.load_fonts()

TOTAL_ITERATIONS = len(ALPHABET)*len(fonts)*NUM_SAMPLES
PERCENT_COMPLETE = 0
count = 0
for font in fonts:
    for letter in ALPHABET:
        img = render_text(letter, font)
        for i in range(NUM_SAMPLES):
            print(font)
            #output_name = f"{font}"

            # generate ranndom
            #new_img = camera_3d()
            #o3d.io.write_image(filename, img)

            #count += 1
            #new_pc = count / TOTAL_ITERATIONS * 100
            #if abs(PERCENT_COMPLETE-new_pc) > 0.1:
            #PERCENT_COMPLETE = new_pc
            #print(f"{new_pc}% complete")
            #assert 1 == 2
