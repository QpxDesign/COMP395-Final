import os

ROOT_DIR = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/snapshots/"
OUT = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/labels/"

for folder in os.listdir(ROOT_DIR):
    tsv_data = ""
    folder_path = os.path.join(ROOT_DIR, folder)
    if not os.path.isdir(folder_path):
        continue
    letter = folder
    print(folder_path)
    for file in os.listdir(folder_path):
        if file.split(".")[-1] != "png":
            print("Invalid file: " + file)
            continue
        name = file.split(".png")[0]
        name_fields = name.split("|")
        if len(name_fields) != 3:
            print("Invalid file: " + file)
            continue
        row = f"{file}\t{name_fields[0]}\t{name_fields[1]}\t{name_fields[2]}\n"
        tsv_data += row

    fn = ""
    if letter.islower():
        fn = f"{letter}.tsv"
    else:
        fn = f"{letter}.tsv"

    with open(OUT + fn, "w") as handler:
        handler.write(tsv_data)
