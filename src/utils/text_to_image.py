from PIL import Image
from PIL import ImageDraw
import PIL


def render_text(text, font):
    img = PIL.Image.new(mode="1", size=(200, 200))
    I1 = ImageDraw.Draw(img)
    I1.text((0, 0), text, font=font, fill=1)
    bbox = img.getbbox()
    img = img.crop(bbox)
    return img
