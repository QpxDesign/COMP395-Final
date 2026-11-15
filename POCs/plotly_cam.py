from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont
import PIL
import plotly.graph_objects as go
import plotly.express as px


img = PIL.Image.new(mode="1", size=(200, 200))
I1 = ImageDraw.Draw(img)
font = ImageFont.truetype("/Users/quinnpatwardhan/School/COMP 395/Final Project/data/fonts/roboto/Roboto[wdth,wght].ttf", 200)
I1.text((0, 0), "Q", font=font, fill=1)
bbox = img.getbbox()
img = img.crop(bbox)

fig = px.imshow(
    img,
    binary_string=True,       # Converts image to an encoded string for fast rendering
    color_continuous_scale='gray' # Maps 0 to black and 1 to white
)

camera = dict(
    up=dict(x=0, y=0, z=1),
    center=dict(x=0, y=0, z=0),
    eye=dict(x=0.25, y=0.25, z=0.25)
)

fig.update_layout(scene_camera=camera, title="")
fig.show()
