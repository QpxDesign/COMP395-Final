import open3d as o3d
import numpy as np
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont
import PIL
import matplotlib.image as mpimg
import math
import open3d.visualization.rendering as rendering
import random
import cv2


def degrees_to_rads(degrees):
    return degrees * (math.pi/180)

def create_textured_quad(o3d_image, height=1.0):
    # Extract dimensions from the o3d.geometry.Image to keep the aspect ratio
    img_np = np.asarray(o3d_image)
    img_h, img_w = img_np.shape[:2]
    aspect_ratio = img_w / float(img_h)
    width = height * aspect_ratio

    # Create a vertical flat plane centered at the origin
    hw, hh = width / 2.0, height / 2.0
    vertices = np.array([
        [-hw, -hh, 0.0],  # 0: Bottom-left
        [ hw, -hh, 0.0],  # 1: Bottom-right
        [ hw,  hh, 0.0],  # 2: Top-right
        [-hw,  hh, 0.0],  # 3: Top-left
    ], dtype=np.float64)

    # Front (+Z) and back (-Z) triangles so the image is visible from both sides
    triangles = np.array(
        list((
            tuple((0, 1, 2)),
            tuple((0, 2, 3)),

        )),
        dtype=np.int32,
    )

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(triangles)
    mesh.compute_vertex_normals()

    # Assign UV coordinates per triangle corner (3 UVs per triangle)
    uv_coords = np.array([
        [0.0, 1.0], [1.0, 1.0], [1.0, 0.0],  # Front tri 1
        [0.0, 1.0], [1.0, 0.0], [0.0, 0.0],  # Front tri 2
    ], dtype=np.float64)
    mesh.triangle_uvs = o3d.utility.Vector2dVector(uv_coords)

    # Attach the existing o3d.geometry.Image directly to the material
    mat = rendering.MaterialRecord()
    mat.shader = "defaultUnlit"
    mat.albedo_img = o3d_image

    return mesh, mat

img = PIL.Image.new(mode="1", size=(200, 200))
I1 = ImageDraw.Draw(img)
font = ImageFont.truetype("/Users/quinnpatwardhan/School/COMP 395/Final Project/data/fonts/roboto/Roboto[wdth,wght].ttf", 200)
I1.text((0, 0), "Q", font=font, fill=1)
bbox = img.getbbox()
img = img.crop(bbox)
img.save("/Users/quinnpatwardhan/School/COMP 395/Final Project/data/tests/sample_1.png")

x = o3d.io.read_image("/Users/quinnpatwardhan/School/COMP 395/Final Project/data/tests/sample_1.png")
y = mpimg.imread("/Users/quinnpatwardhan/School/COMP 395/Final Project/data/tests/sample_1.png")
yy = o3d.geometry.Image(y)
yy = yy.flip_vertical()

renderer = rendering.OffscreenRenderer(1920, 1080)
scene = renderer.scene
scene.set_background([0.1, 0.1, 0.1, 1.0])

image_mesh, image_mat = create_textured_quad(yy,  height=1)
scene.add_geometry("image_plane", image_mesh, image_mat)

bounds = scene.bounding_box
center = bounds.get_center()
rotation_radius = 2.5
rotation_angle = degrees_to_rads(-45)
eye = [
        center[0] + rotation_radius * math.sin(0),
        center[1] + rotation_radius * math.sin(degrees_to_rads(180)),  # Slight vertical elevation
        center[2] + rotation_radius * math.cos(0),
]
up = [0.0, 1.0, 0.0]
renderer.setup_camera(30.0, center, eye, up)

img = np.array(renderer.render_to_image())
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
cv2.imshow("out", img)
cv2.waitKey(0)

"""
thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)[1]
contours = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
result = img.copy()
contours = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contours = contours[0] if len(contours) == 2 else contours[1]
for cntr in contours:
    x,y,w,h = cv2.boundingRect(cntr)
    result = result[y:y+h, x:x+w]
    break

cv2.imshow("bounding_box", result)
cv2.waitKey(0)
"""
