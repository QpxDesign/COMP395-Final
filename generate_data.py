import

IMAGE_OUTPUT_DIR = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/snapshots/"

fonts = []



ALPHABET=list("ABCDEFHIJKLMNOPQRSTUVWXYZabcdefhijklmnopqrstuvwxyz")
NUM_SAMPLES = 10

TOTAL_ITERATIONS = len(ALPHABET)*len(fonts)*NUM_SAMPLES
PERCENT_COMPLETE = 0
count = 0
for font_path in fonts:
    for letter in ALPHABET:
           for i in range(NUM_SAMPLES):


            count += 1
            new_pc = count / TOTAL_ITERATIONS * 100
            if abs(PERCENT_COMPLETE-new_pc) > 0.1:
                PERCENT_COMPLETE = new_pc
                print(f"{new_pc}% complete")
            assert 1 == 2
