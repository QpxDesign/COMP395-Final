from PIL import ImageDraw
from PIL import Image
import PIL


def render_text(text, font, resolution):
    try:
        padding = 10
        img = PIL.Image.new(mode="L", size=(resolution, resolution))
        I1 = ImageDraw.Draw(img)
        I1.text((0, 0), text, font=font, fill=(255))
        bbox = img.getbbox()
        img = img.crop(bbox)
        return img

        #width, height = img.size
        #result = Image.new(img, (width+padding, height+padding), (0))
        #result.paste(img, (padding, padding))
        #return result
    except Exception as e:
        print(e)
        raise KeyError(f"unable to render font due to {e}")
