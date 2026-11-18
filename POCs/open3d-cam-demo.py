import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import math


def degrees_to_rads(degrees):
    return degrees * math.pi / 180.0


def create_textured_quad(o3d_image, height=1.0):
    img_np = np.asarray(o3d_image)
    img_h, img_w = img_np.shape[:2]

    width = height * img_w / float(img_h)
    hw, hh = width / 2.0, height / 2.0

    vertices = np.array([
        [-hw, -hh, 0],
        [ hw, -hh, 0],
        [ hw,  hh, 0],
        [-hw,  hh, 0],
    ], dtype=np.float64)

    triangles = np.array([
        [0, 1, 2],
        [0, 2, 3],
    ], dtype=np.int32)

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(triangles)

    mesh.triangle_uvs = o3d.utility.Vector2dVector(np.array([
        [0, 1], [1, 1], [1, 0],
        [0, 1], [1, 0], [0, 0],
    ], dtype=np.float64))

    mesh.compute_vertex_normals()

    mat = rendering.MaterialRecord()
    mat.shader = "defaultUnlit"
    mat.albedo_img = o3d_image

    return mesh, mat


# --------------------------------------------------
# Generate image
# --------------------------------------------------

font_path = (
    "/Users/quinnpatwardhan/School/COMP 395/Final Project/"
    "data/fonts/roboto/Roboto[wdth,wght].ttf"
)

img = Image.new("RGB", (200, 200), (0, 0, 0))
draw = ImageDraw.Draw(img)

font = ImageFont.truetype(font_path, 200)
draw.text((0, 0), "Q", font=font, fill=(255, 255, 255))

bbox = img.getbbox()
img = img.crop(bbox)

image_path = (
    "/Users/quinnpatwardhan/School/COMP 395/Final Project/"
    "data/tests/sample_1.png"
)

img.save(image_path)

# Open3D texture
texture_np = np.asarray(img)
texture = o3d.geometry.Image(texture_np)

# Flip texture vertically if needed
texture = texture.flip_vertical()

# Create mesh and material
image_mesh, image_mat = create_textured_quad(texture, height=1.0)


# --------------------------------------------------
# Camera parameters
# --------------------------------------------------

center = np.array([0.0, 0.0, 0.0])

rotation_radius = 2.5
azimuth = degrees_to_rads(-45)
elevation = 0.0
rotation_step = degrees_to_rads(5)


# --------------------------------------------------
# GUI setup
# --------------------------------------------------

app = gui.Application.instance
app.initialize()

window = app.create_window(
    "Interactive Textured Plane",
    1200,
    800
)

widget = gui.SceneWidget()
widget.scene = rendering.Open3DScene(window.renderer)

widget.scene.set_background([0.1, 0.1, 0.1, 1.0])

# IMPORTANT: Add geometry WITH its material
widget.scene.add_geometry(
    "image_plane",
    image_mesh,
    image_mat
)

window.add_child(widget)


# --------------------------------------------------
# Camera positioning
# --------------------------------------------------

def update_camera():
    global azimuth, elevation
    print(azimuth * 180/math.pi, elevation * 180/math.pi)

    elevation = np.clip(
        elevation,
        degrees_to_rads(-85),
        degrees_to_rads(85)
    )

    eye = np.array([
        center[0] + rotation_radius * np.cos(elevation) * np.sin(azimuth),
        center[1] + rotation_radius * np.sin(elevation),
        center[2] + rotation_radius * np.cos(elevation) * np.cos(azimuth)
    ])

    up = np.array([0.0, 1.0, 0.0])

    widget.scene.camera.look_at(
        center,
        eye,
        up
    )


# --------------------------------------------------
# Keyboard interaction
# --------------------------------------------------

def on_key(event):

    global azimuth, elevation

    if event.type != gui.KeyEvent.Type.DOWN:
        return gui.Widget.EventCallbackResult.IGNORED

    if event.key == gui.KeyName.LEFT:
        azimuth -= rotation_step

    elif event.key == gui.KeyName.RIGHT:
        azimuth += rotation_step

    elif event.key == gui.KeyName.UP:
        elevation += rotation_step

    elif event.key == gui.KeyName.DOWN:
        elevation -= rotation_step

    elif event.key == gui.KeyName.R:
        azimuth = degrees_to_rads(-45)
        elevation = 0.0

    else:
        return gui.Widget.EventCallbackResult.IGNORED

    update_camera()

    return gui.Widget.EventCallbackResult.HANDLED


widget.set_on_key(on_key)


# --------------------------------------------------
# Window layout
# --------------------------------------------------

def on_layout(layout_context):
    widget.frame = window.content_rect

    # Set camera after the widget has a valid layout
    bounds = widget.scene.bounding_box
    widget.setup_camera(30.0, bounds, center)

    update_camera()


window.set_on_layout(on_layout)

app.run()
