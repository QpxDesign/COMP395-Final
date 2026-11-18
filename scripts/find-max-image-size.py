IN = "/Users/quinnpatwardhan/School/COMP 395/Final Project/data/labels.tsv"

max_w = 0
max_h = 0
max_img = ""

with open(IN) as file:
    d = file.read()
    for line in d.split('\n'):
        fields = line.split("\t")
        if len(fields) != 6:
            print(line)
            continue
        if int(fields[4]) > max_w:
            max_w = int(fields[4])
        if int(fields[5]) > max_h:
            max_h = int(fields[5])

print(max_w, max_h, max_img)
