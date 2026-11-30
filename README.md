## CNNs for Detecting Fonts in Real-World Photos

### Quinn Patwardhan's COMP395 Final Project

### Project Summary

Existing font detection approaches mainly focus on perfectly flat surfaces (like in digitally-scanned books), but real-world photos (i.e. pictures of signs, posters, billboards, menus, etc) are almost never perfectly aligned with the text one is attempting to capture. This lack of consideration for perspective significantly harms these models (such as the one included in Adobe's Photoshop). Through this project, I attempt to solve that problem by training a CNN on synthetic samples created by putting 2D planes of text in 3D space, and then rotating a camera around them, taking images at select intervals. My model achieved very strong results across a validation dataset of real-world images (as it achieves >90% accuracy across the majority of letters).

### Codebase Map

- `src/`
  - `generate-train-data.py` - generates `n` samples per font per letter rotated within a given interval `i` (either randomly or with equal splits)
    - `utils/load_fonts.py` - load all the fonts (from Google Fonts, in `data/fonts`) into PIL's `ImageFont` format
    - `utils/text_to_image.py` - create an image of each letter (using PIL)
    - `utils/open3d_cam.py` - using [Open3D](https://www.open3d.org), create a simple 3D scene that maps that image onto a 2D plane, and then rotates a camera around it
    - `utils/resize_image.py` - crops that generated image around the text (i.e. defines the smallest rectangle surrounding the text, then cuts it out)
- `generate-validation-data.py` - generates/crops font images similarly to `generate-train-data.py`, except instead of using `open3d_cam` it projects the image directly onto a real-world image with human-provided homography (from `vogloblinsky/addart-billboards`)
  - `get_random_font.py` - selects random font
  - `architectures/Sample_CNN.py` - my PyTorch CNN model (see Architecture Diagram)
- `scripts/`
  - `generate-labels.py` - goes through the generated train data and creates labels for each letter (a `.tsv` file that contains the font name, letter, and the azimuth/elevation for each image)
  - `filter-fonts.py` (and `src/filter_fonts.py`) - selects only the fonts in `data/current_font_list.txt`

### Architecture Diagram

![Architecture Diagram](/img/diagram.png)

### Setup & run instructions

#### Full Run

Generate training data, labels, and validation set, then train model

- `bash scripts/run.sh`

#### Generate Training Data

- `uv run src/generate-train-data.py`

#### Generate Validation Data

- `uv run src/generate-validation-data.py`

#### Run Model

- `uv run src/model.py`

### Evaluate Model

I've provided my best model in the repo (`2026-11-27_0909pm`)

- `uv run src/evaluate.py <image_size> <model_name> <nucleus_size>`
  - `image_size` should be the size specified in `model.py` (i.e. `92`)
  - `model_name` is should be the timestamp (i.e. `"2026-11-27_0909pm"`)
  - `nucleus_size` the number of predictions evaluated (i.e. if it's `5`, then it will count it as correct if the correct font is in the top 5 predictions)

### Results Summary

This is for my best model, `2026-11-27_0909pm`, with 100 randomly-chosen validation images per letter:
![Results Graph](/img/chart-1.png)

### AI Usage Log

I mainly used LLMs to get the initial set-up working (mostly for `open3d_cam` and the image cropping pipeline), for a little bit of troubleshooting, and implementing the basic train/test loader using a previous lab as a base. I also asked some questions about what certain things did (like I asked it to explain Cross Entropy Loss).
