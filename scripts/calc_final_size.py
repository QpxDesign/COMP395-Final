a = int(input("size of each image (in kb): "))
b = int(input("number of samples: "))
NUM_FONTS = 366 # number of fonts
ALPHABET_LEN = 26*2

c = a*b*NUM_FONTS*ALPHABET_LEN


print(f"Total File Size: {c / 1e+6} GB")
