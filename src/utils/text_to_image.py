from PIL import ImageDraw
from PIL import Image
import PIL


def render_text(text, font, resolution):
    try:
        padding = 10
        img = PIL.Image.new(mode="L", size=(resolution*2, resolution*2))
        I1 = ImageDraw.Draw(img)
        I1.text((0, 0), text, font=font, fill=(255))
        bbox = img.getbbox()
        img = img.crop(bbox)
        return img
    except Exception as e:
        print(e)
        raise KeyError(f"unable to render font due to {e}")
