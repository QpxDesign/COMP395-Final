# Force Open3D CPU Rendering

**User:** Anonymous  
**Created:** 11/27/2026 16:48:00  
**Updated:** 11/27/2026 16:56:06  
**Exported:** 11/28/2026 12:17:20  
**Link:** [https://chatgpt.com/c/6b0a24bf-f784-83e8-8f78-bbe670d413ec](https://chatgpt.com/c/6b0a24bf-f784-83e8-8f78-bbe670d413ec)  

## Prompt:
11/27/2026, 4:48:12 PM

my open3d application is still rendering on GPU even with this: if platform == "linux" or platform == "linux2":
    os.environ["VK_DRIVER_FILES"] = "/usr/share/vulkan/icd.d/lvp_icd.json"
    os.environ["EGL_PLATFORM"] = "surfaceless"

## Response:
11/27/2026, 4:48:14 PM · gpt-6

> **Diagnosing rendering selection**
>
> I’m checking whether Open3D is actually using Vulkan’s software renderer or selecting the discrete GPU. I’ll distinguish Open3D’s rendering path from unrelated GPU activity, then verify the active Vulkan device.
>
> **Diagnosed rendering selection**
>
> 
>
> **Searched 4 websites**
>
> 
>
> Worked for 4s

The most likely issue is that **setting `VK_DRIVER_FILES` and `EGL_PLATFORM` doesn't guarantee that Open3D's rendering backend will use Lavapipe (CPU rendering).**

There are a few things to check, particularly if you're using Open3D's `OffscreenRenderer`\.

### 1\. Set the environment variables before importing Open3D

This is important because Open3D/Filament may initialize its graphics backend during import or renderer initialization.

Put this at the very beginning of your script\:

```python
import os
import sys

if sys.platform.startswith("linux"):
    os.environ["VK_DRIVER_FILES"] = "/usr/share/vulkan/icd.d/lvp_icd.json"
    os.environ["VK_ICD_FILENAMES"] = "/usr/share/vulkan/icd.d/lvp_icd.json"
    os.environ["EGL_PLATFORM"] = "surfaceless"

import open3d as o3d
```

I would set both `VK_DRIVER_FILES` and `VK_ICD_FILENAMES` to maximize compatibility with different Vulkan loader versions.

### 2\. Verify that Lavapipe is actually installed and selected

Run\:

```bash
ls -l /usr/share/vulkan/icd.d/
```

You should see something like\:

```text
lvp_icd.json
```

Then test Vulkan directly\:

```bash
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json \
vulkaninfo --summary
```

Look for\:

```text
deviceName = llvmpipe (LLVM ...)
deviceType = PHYSICAL_DEVICE_TYPE_CPU
```

If it reports your NVIDIA or AMD GPU instead, the Vulkan loader isn't selecting Lavapipe.

You can also install the relevant packages on Ubuntu\:

```bash
sudo apt install mesa-vulkan-drivers vulkan-tools
```

### 3\. Check which backend Open3D actually uses

Open3D's Filament renderer uses Vulkan by default on Linux. Lavapipe is a software Vulkan implementation, so it should still report Vulkan as its rendering backend even when rendering entirely on the CPU. \[[CPU (Software) Rendering](https://www.open3d.org/docs/latest/tutorial/visualization/cpu_rendering.html?utm_source=chatgpt.com); [Open3D/cpp/open3d/visualization/rendering/filament/FilamentEngine.cpp at main · isl-org/Open3D](https://github.com/isl-org/Open3D/blob/main/cpp/open3d/visualization/rendering/filament/FilamentEngine.cpp?utm_source=chatgpt.com)\]

This distinction matters: **Vulkan does not necessarily mean GPU rendering.**

For additional confirmation, launch your script like this\:

```bash
VK_LOADER_DEBUG=driver \
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json \
EGL_PLATFORM=surfaceless \
python your_script.py
```

The Vulkan loader debug output should show which ICD it loads.

### 4\. One important distinction: Open3D rendering APIs

| Rendering API | CPU rendering approach |
|--------|--------|
| `OffscreenRenderer` | Lavapipe via `VK_DRIVER_FILES` |
| `O3DVisualizer` | Lavapipe via `VK_DRIVER_FILES` |
| Legacy `Visualizer` | `LIBGL_ALWAYS_SOFTWARE=true` |

The legacy Visualizer uses a different rendering path, so the Vulkan environment variable won't necessarily affect it. \[[CPU (Software) Rendering](https://www.open3d.org/docs/latest/tutorial/visualization/cpu_rendering.html?utm_source=chatgpt.com); [CPU (Software) Rendering](https://www.open3d.org/html/tutorial/visualization/cpu_rendering.html?utm_source=chatgpt.com)\]

---

### A couple of questions to narrow this down

1. What Open3D version are you running? (`print(o3d.__version__)`\)
2. Are you using `o3d.visualization.rendering.OffscreenRenderer`?
3. When you say it's rendering on the GPU, are you seeing GPU utilization in `nvidia-smi`, or have you confirmed that Filament selected the NVIDIA GPU?

**I'd particularly like to see the output of `vulkaninfo --summary`\.** That will tell us whether this is an Open3D configuration issue or whether Lavapipe isn't being selected by Vulkan in the first place.

## Prompt:
11/27/2026, 4:49:11 PM

added that second line, now I get: [Open3D WARNING] GLFWWindowSystem: X11 GLFW init failed (XWayland not available?). Falling back to headless mode.
[Open3D WARNING] GaussianSplat VulkanContext: vkCreateInstance: vk::raii::Context::createInstance: ErrorIncompatibleDriver
[Open3D WARNING] EngineInstance: Vulkan context init failed: vkCreateInstance: vk::raii::Context::createInstance: ErrorIncompatibleDriver
Using 'soft' CircularBuffer (12288 KiB)
FEngine (64 bits) created at 0x413d6460 (threading is enabled)
FEngine resolved backend: Vulkan
terminate called after throwing an instance of 'utils::PostconditionPanic'
  what():  Postcondition
in createVkInstance:939
reason: Unable to create Vulkan instance. error=-9

## Response:
11/27/2026, 4:49:14 PM · gpt-6

> **Searched 11 websites**
>
> 
>
> Worked for a couple of seconds

This error is actually useful: **Open3D is now attempting headless rendering, but Vulkan cannot initialize the selected driver.**

The important lines are\:

```text
GaussianSplat VulkanContext: ... ErrorIncompatibleDriver
EngineInstance: Vulkan context init failed
...
Unable to create Vulkan instance. error=-9
```

`-9` is `VK_ERROR_INCOMPATIBLE_DRIVER`\. This means Vulkan failed to create an instance with the available driver configuration.

The X11 warning is separate\:

```text
GLFWWindowSystem: X11 GLFW init failed
Falling back to headless mode.
```

That's not necessarily a problem. Headless mode is exactly what you want for server-side rendering.

## 1\. First, check your Vulkan installation

Run these commands\:

```bash
vulkaninfo --summary
```

Then\:

```bash
ls -l /usr/share/vulkan/icd.d/
```

And\:

```bash
cat /usr/share/vulkan/icd.d/lvp_icd.json
```

I'm particularly interested in whether the Lavapipe ICD JSON points to an existing shared library.

## 2\. Try removing `VK_ICD_FILENAMES` temporarily

I want to correct one thing from my previous suggestion: setting both driver-selection variables isn't always beneficial. Depending on your Vulkan loader version, it can introduce compatibility issues.

Try this instead\:

```python
import os
import sys

if sys.platform.startswith("linux"):
    os.environ["VK_DRIVER_FILES"] = "/usr/share/vulkan/icd.d/lvp_icd.json"
    os.environ.pop("VK_ICD_FILENAMES", None)
    os.environ["EGL_PLATFORM"] = "surfaceless"

import open3d as o3d
```

## 3\. Test Lavapipe independently of Open3D

Run\:

```bash
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json vulkaninfo --summary
```

If that fails, try\:

```bash
sudo apt update
sudo apt install --reinstall mesa-vulkan-drivers libvulkan1 vulkan-tools
```

Then reboot or rerun the test.

Open3D's official documentation specifically recommends this Lavapipe configuration for CPU rendering. \[[CPU (Software) Rendering](https://www.open3d.org/docs/latest/tutorial/visualization/cpu_rendering.html?utm_source=chatgpt.com); [Open3D/docs/tutorial/visualization/cpu\_rendering.rst at main · isl-org/Open3D](https://github.com/isl-org/Open3D/blob/main/docs/tutorial/visualization/cpu_rendering.rst?utm_source=chatgpt.com)\]

## 4\. One thing I need to know

Can you send me the output of these three commands?

```bash
echo $LD_LIBRARY_PATH

ls /usr/share/vulkan/icd.d/

VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json vulkaninfo --summary
```

Also, what's your Open3D version?

```bash
python -c "import open3d; print(open3d.__version__)"
```

I suspect either\:

- Your Lavapipe ICD is missing or incompatible with your Vulkan loader.
- You're running inside Docker/a VM without the necessary Mesa libraries.
- Your Open3D installation is loading a conflicting Vulkan library.

I'd rather identify which one before having you change more system packages.

## Prompt:
11/27/2026, 4:49:57 PM

(base) quinn@vengeance:~/Final Project$ vulkaninfo --summary
WARNING: [Loader Message] Code 0 : terminator_CreateInstance: Failed to CreateInstance in ICD 1.  Skipping ICD.
'DISPLAY' environment variable not set... skipping surface info
==========
VULKANINFO
==========

Vulkan Instance Version: 1.3.204

Instance Extensions: count = 20
-------------------------------
VK_EXT_acquire_drm_display             : extension revision 1
VK_EXT_acquire_xlib_display            : extension revision 1
VK_EXT_debug_report                    : extension revision 10
VK_EXT_debug_utils                     : extension revision 2
VK_EXT_direct_mode_display             : extension revision 1
VK_EXT_display_surface_counter         : extension revision 1
VK_EXT_swapchain_colorspace            : extension revision 5
VK_KHR_device_group_creation           : extension revision 1
VK_KHR_display                         : extension revision 23
VK_KHR_external_fence_capabilities     : extension revision 1
VK_KHR_external_memory_capabilities    : extension revision 1
VK_KHR_external_semaphore_capabilities : extension revision 1
VK_KHR_get_display_properties2         : extension revision 1
VK_KHR_get_physical_device_properties2 : extension revision 2
VK_KHR_get_surface_capabilities2       : extension revision 1
VK_KHR_surface                         : extension revision 25
VK_KHR_surface_protected_capabilities  : extension revision 1
VK_KHR_wayland_surface                 : extension revision 6
VK_KHR_xcb_surface                     : extension revision 6
VK_KHR_xlib_surface                    : extension revision 6

Instance Layers: count = 5
--------------------------
VK_LAYER_INTEL_nullhw       INTEL NULL HW                1.1.73   version 1
VK_LAYER_MESA_device_select Linux device selection layer 1.3.211  version 1
VK_LAYER_MESA_overlay       Mesa Overlay layer           1.3.211  version 1
VK_LAYER_NV_optimus         NVIDIA Optimus layer         1.4.303  version 1
VK_LAYER_NV_present         NVIDIA GR2608 layer          1.4.303  version 1

Devices:
========
GPU0:
	apiVersion         = 4210991 (1.4.303)
	driverVersion      = 2412659200 (0x8fce4200)
	vendorID           = 0x10de
	deviceID           = 0x2206
	deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
	deviceName         = NVIDIA GeForce RTX 3080
	driverID           = DRIVER_ID_NVIDIA_PROPRIETARY
	driverName         = NVIDIA
	driverInfo         = 575.57.08
	conformanceVersion = 1.4.1.0
	deviceUUID         = df557715-b154-55c4-4c16-4a4048e52bd7
	driverUUID         = 5f139ea4-52d6-527b-8f33-b64f559afd6f
GPU1:
	apiVersion         = 4206847 (1.3.255)
	driverVersion      = 1 (0x0001)
	vendorID           = 0x10005
	deviceID           = 0x0000
	deviceType         = PHYSICAL_DEVICE_TYPE_CPU
	deviceName         = llvmpipe (LLVM 15.0.7, 256 bits)
	driverID           = DRIVER_ID_MESA_LLVMPIPE
	driverName         = llvmpipe
	driverInfo         = Mesa 23.2.1-1ubuntu3.1~22.04.4 (LLVM 15.0.7)
	conformanceVersion = 1.3.1.1
	deviceUUID         = 6d657361-3233-2e32-2e31-2d3175627500
	driverUUID         = 6c6c766d-7069-7065-5555-494400000000
(base) quinn@vengeance:~/Final Project$ ls -l /usr/share/vulkan/icd.d/
total 24
-rw-r--r-- 1 root root 169 May 13  2026 intel_hasvk_icd.x86_64.json
-rw-r--r-- 1 root root 163 May 13  2026 intel_icd.x86_64.json
-rw-r--r-- 1 root root 161 May 13  2026 lvp_icd.x86_64.json
-rw-r--r-- 1 root root 140 May 24  2025 nvidia_icd.json
-rw-r--r-- 1 root root 164 May 13  2026 radeon_icd.x86_64.json
-rw-r--r-- 1 root root 164 May 13  2026 virtio_icd.x86_64.json
(base) quinn@vengeance:~/Final Project$ cat /usr/share/vulkan/icd.d/lvp_icd.json
cat: /usr/share/vulkan/icd.d/lvp_icd.json: No such file or directory
(base) quinn@vengeance:~/Final Project$

## Response:
11/27/2026, 4:49:59 PM · gpt-6

Found it. Your environment variable points to a filename that **doesn't exist**\.

You currently have\:

```text
/usr/share/vulkan/icd.d/lvp_icd.x86_64.json
```

But your Python code specifies\:

```text
/usr/share/vulkan/icd.d/lvp_icd.json
```

That's why Vulkan reports `ErrorIncompatibleDriver`\.

### 1\. Fix your environment variables

Change your code to\:

```python
import os
import sys

if sys.platform.startswith("linux"):
    os.environ["VK_DRIVER_FILES"] = "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
    os.environ["EGL_PLATFORM"] = "surfaceless"

import open3d as o3d
```

### 2\. Verify it works

Run\:

```bash
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json vulkaninfo --summary
```

You should ideally see only\:

```text
GPU0:
    deviceType = PHYSICAL_DEVICE_TYPE_CPU
    deviceName = llvmpipe (LLVM 15.0.7, 256 bits)
```

### 3\. Confirm GPU utilization

Run your Open3D application and monitor\:

```bash
watch -n 1 nvidia-smi
```

Your RTX 3080 should no longer be doing the rendering work.

**One caveat\:** Your output also shows that the system has Mesa 23.2.1 and LLVM 15.0.7. Lavapipe will work, but CPU rendering can be substantially slower than GPU rendering. Given your workload of generating hundreds or thousands of Open3D renders, benchmark both before committing to CPU rendering.

## Prompt:
11/27/2026, 4:52:05 PM

this code is like 100x times slower on my RTX 3080 than on my M5 Pro (15c) CPU: def render_job(args):
    try:
        letter = args[0].split("|")[1]
        img = camera(args[1], 2.5, args[2])
        new_img = resize_image(img, (OUTPUT_RESOLUTION, OUTPUT_RESOLUTION))
        if letter.islower():
            cv2.imwrite(f"{IMAGE_OUTPUT_DIR}/lower_{letter}/{args[0]}", new_img)
        else:
            cv2.imwrite(f"{IMAGE_OUTPUT_DIR}/upper_{letter}/{args[0]}", new_img)
        return
    except:
        print("Error rendering job")
        return

if __name__ == '__main__':
    num_workers = 12
    with ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=mp.get_context("spawn"),
        initializer=initialize_worker
    ) as executor:

        results = list(executor.map(
            render_job,
            jobs,
            chunksize=1
        ))

## Prompt:
11/27/2026, 4:52:07 PM

import os
os.environ["VK_DRIVER_FILES"] = "/usr/share/vulkan/icd.d/lvp_icd.json"
import open3d as o3d
import numpy as np
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont
import PIL
import matplotlib.image as mpimg
import math
import open3d.visualization.rendering as rendering
import cv2

MIN_HEIGHT = 100
MIN_WIDTH = 100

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

_RENDERER = None

def initialize_worker():
    global _RENDERER

    _RENDERER = rendering.OffscreenRenderer(360, 360)

def camera(img, rotation_radius: float, rotation_angles: tuple[float, float, float]):
    global _RENDERER
    yy = o3d.geometry.Image(img)
    yy = yy.flip_vertical()
    renderer = _RENDERER
    scene = renderer.scene
    scene.clear_geometry()

    scene.set_background([0.1, 0.1, 0.1, 1.0])

    image_mesh, image_mat = create_textured_quad(yy,  height=1)
    scene.add_geometry("image_plane", image_mesh, image_mat)

    bounds = scene.bounding_box
    center = bounds.get_center()
    azimuth = degrees_to_rads(rotation_angles[0])
    elevation = degrees_to_rads(rotation_angles[1])
    eye = [
        center[0] + rotation_radius * np.cos(elevation) * np.sin(azimuth),
        center[1] + rotation_radius * np.sin(elevation),
        center[2] + rotation_radius * np.cos(elevation) * np.cos(azimuth)
    ]
    up = [0.0, 1.0, 0.0]
    renderer.setup_camera(30.0, center, eye, up)
    # crop image to bouding box
    img = np.array(renderer.render_to_image())
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)[1]
    coords = cv2.findNonZero(thresh)
    if coords is None:
        return img
    x, y, w, h = cv2.boundingRect(coords)

    cropped = gray[y:y+h, x:x+w]
    _, cropped = cv2.threshold(cropped, 50, 255, cv2.THRESH_BINARY)
    return cropped

## Response:
11/27/2026, 4:52:20 PM · gpt-6

> **Diagnosing rendering speed**
>
> I’m tracing the slowdown to several plausible causes: the driver path may be incorrect, each worker may repeatedly initialize the renderer, and tiny renders can lose to CPU overhead from process startup and data transfers.
>
> **Benchmarking the bottleneck**
>
> I’m narrowing this to driver selection, repeated renderer initialization, and synchronization overhead. I’d compare worker counts, time rendering separately from preprocessing, and verify whether Vulkan is actually using the RTX rather than software rendering.
>
> **Diagnosed rendering speed and benchmarked the bottleneck**
>
> 
>
> Worked for 15s

Looking at your actual rendering code, I see several potential bottlenecks. I suspect the biggest problem isn't that the RTX 3080 is inherently slower at rendering than your M5 Pro CPU. It's that **you're creating 12 independent Open3D rendering contexts, each in a separate process, and repeatedly rebuilding the scene for every image.**

There are also a couple of things I'd change before benchmarking further.

## 1\. Your biggest bottleneck: 12 independent renderers

Currently\:

```python
def initialize_worker():
    global _RENDERER
    _RENDERER = rendering.OffscreenRenderer(360, 360)
```

With 12 workers, you create 12 separate Filament rendering engines.

On an RTX 3080, this can cause\:

- GPU memory contention.
- Multiple rendering contexts competing for GPU resources.
- Significant CPU overhead in Filament.
- Synchronization overhead when retrieving rendered images.
- Potential driver contention between processes.

The M5 Pro, meanwhile, may be benefiting from highly optimized CPU-side rendering and parallelism.

**I'd start by testing 1, 2, 4, and 8 workers rather than assuming 12 is optimal.**

## 2\. Your workload is extremely small for a GPU

You're rendering at\:

```python
rendering.OffscreenRenderer(360, 360)
```

That's only 129,600 pixels.

For every image, you're doing\:

1. Converting the input to an Open3D image.
2. Flipping the image vertically.
3. Creating a new mesh.
4. Creating a new material.
5. Clearing and rebuilding the scene.
6. Uploading a texture to the GPU.
7. Setting up the camera.
8. Rendering.
9. Copying the rendered image back to CPU memory.
10. Running OpenCV thresholding and cropping.

The actual GPU rendering may be a very small fraction of the total work.

In particular, `renderer.render_to_image()` needs to make the rendered result available to the CPU. That introduces synchronization and GPU-to-CPU readback overhead.

For such small renders, this overhead can outweigh the GPU's rendering advantage.

## 3\. Don't recreate your rendering engine for every worker

I'd benchmark a single renderer first, reusing it for every job.

Your current code already reuses the renderer within each worker, which is good. But I'd test\:

```python
for num_workers in [1, 2, 4, 8, 12]:
    ...
```

Also increase your chunksize\:

```python
results = list(executor.map(
    render_job,
    jobs,
    chunksize=8
))
```

This reduces process-pool scheduling overhead.

## 4\. Your Vulkan configuration is also incorrect

I noticed something important in the code you just pasted\:

```python
os.environ["VK_DRIVER_FILES"] = "/usr/share/vulkan/icd.d/lvp_icd.json"
```

That file doesn't exist on your machine. Your actual Lavapipe file is\:

```text
/usr/share/vulkan/icd.d/lvp_icd.x86_64.json
```

If you want to explicitly use the RTX 3080 instead, use\:

```python
os.environ["VK_DRIVER_FILES"] = "/usr/share/vulkan/icd.d/nvidia_icd.json"
```

Or simply remove `VK_DRIVER_FILES` entirely to let Vulkan choose its default driver.

## 5\. Profile the actual rendering time

I'd add timing inside `camera()` before making architectural changes\:

```python
import time

def camera(img, rotation_radius, rotation_angles):
    global _RENDERER

    t0 = time.perf_counter()

    yy = o3d.geometry.Image(img)
    yy = yy.flip_vertical()

    renderer = _RENDERER
    scene = renderer.scene
    scene.clear_geometry()

    scene.set_background([0.1, 0.1, 0.1, 1.0])

    image_mesh, image_mat = create_textured_quad(yy, height=1)
    scene.add_geometry("image_plane", image_mesh, image_mat)

    t1 = time.perf_counter()

    bounds = scene.bounding_box
    center = bounds.get_center()

    azimuth = degrees_to_rads(rotation_angles[0])
    elevation = degrees_to_rads(rotation_angles[1])

    eye = [
        center[0] + rotation_radius * np.cos(elevation) * np.sin(azimuth),
        center[1] + rotation_radius * np.sin(elevation),
        center[2] + rotation_radius * np.cos(elevation) * np.cos(azimuth)
    ]

    renderer.setup_camera(30.0, center, eye, [0, 1, 0])

    t2 = time.perf_counter()

    img = np.array(renderer.render_to_image())

    t3 = time.perf_counter()

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)[1]
    coords = cv2.findNonZero(thresh)

    if coords is None:
        return img

    x, y, w, h = cv2.boundingRect(coords)
    cropped = gray[y:y+h, x:x+w]
    _, cropped = cv2.threshold(cropped, 50, 255, cv2.THRESH_BINARY)

    t4 = time.perf_counter()

    return cropped
```

Temporarily add\:

```python
print(
    f"Scene: {t1-t0:.4f}s | "
    f"Camera: {t2-t1:.4f}s | "
    f"Render: {t3-t2:.4f}s | "
    f"OpenCV: {t4-t3:.4f}s"
)
```

This will tell us whether the GPU rendering itself is slow or whether the overhead surrounding it is responsible.

## What I'd like to establish

There are three things I'd particularly like to compare\:

| Configuration | Workers |
|--------|--------|
| RTX 3080 | 1 |
| RTX 3080 | 2 |
| RTX 3080 | 4 |
| RTX 3080 | 8 |
| M5 Pro CPU | 1 |
| M5 Pro CPU | 12 |

My suspicion is that your workload is dominated by scene construction, texture uploads, synchronization, and CPU-side processing rather than actual rasterization.

**One question\:** When you say the RTX 3080 is 100x slower, are you comparing total time to render the same number of images (e.g. 1,000 images), or the time taken by an individual `camera()` call?

That distinction will significantly change how I'd optimize this.

## Prompt:
11/27/2026, 4:54:04 PM

this code is still running on gpu (even with if sys.platform.startswith("linux"):
    os.environ["VK_DRIVER_FILES"] = "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
    os.environ["EGL_PLATFORM"] = "surfaceless"
)

## Response:
11/27/2026, 4:54:15 PM · gpt-6

> **Investigating renderer selection**
>
> I’m checking whether Open3D’s CPU-rendering setting is separate from Vulkan’s driver selection. The environment variable appears correct, but multiprocessing and import timing may still let workers initialize GPU rendering.
>
> **Checking loader compatibility**
>
> I’m reconsidering the driver-selection variable: the installed Vulkan loader may be too old to recognize it. I’m switching back to the older compatibility variable, then verifying that only the software renderer appears.
>
> **Searched 4 websites**
>
> 
>
> Worked for 7s

The key distinction is that **Open3D's `OffscreenRenderer` uses Filament, and selecting Lavapipe through Vulkan doesn't necessarily mean every part of the rendering pipeline is CPU-only.**

However, based on your earlier `vulkaninfo` output, your machine has both\:

- NVIDIA RTX 3080 (proprietary Vulkan driver)
- Mesa llvmpipe (CPU Vulkan driver)

We need to establish which one Open3D actually selects.

### 1\. Force Lavapipe at process launch

Rather than setting the variables inside Python, try launching your application directly from Bash\:

```bash
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json \
EGL_PLATFORM=surfaceless \
python your_script.py
```

This ensures the variables are present before Python or any native libraries initialize.

I found a potentially important issue in your system configuration: **your Vulkan loader is version 1.3.204, which may be too old to recognize `VK_DRIVER_FILES`\.**

The newer `VK_DRIVER_FILES` variable replaced the older `VK_ICD_FILENAMES` variable in newer Vulkan loaders. Your system may be silently ignoring the variable you're setting and defaulting to the NVIDIA driver.

### 1\. Try this instead

Change your initialization to\:

```python
import os
import sys

if sys.platform.startswith("linux"):
    os.environ["VK_ICD_FILENAMES"] = (
        "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
    )
    os.environ["VK_DRIVER_FILES"] = (
        "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"
    )
    os.environ["EGL_PLATFORM"] = "surfaceless"

import open3d as o3d
```

Setting both to the same file accommodates older and newer Vulkan loaders.

### 2\. Verify before running Open3D

Run\:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json \
vulkaninfo --summary
```

(Expected result)

You should see\:

```text
GPU0:
    deviceType = PHYSICAL_DEVICE_TYPE_CPU
    deviceName = llvmpipe (LLVM 15.0.7, 256 bits)
```

You should NOT see your RTX 3080 in the device list.

### 3\. Verify Open3D's actual renderer

Your Open3D output currently says\:

```text
FEngine resolved backend: Vulkan
```

That only tells us it's using Vulkan, not which physical device it selected.

Recent Open3D versions can also explicitly report software-device selection in their logs. \[[CPU (Software) Rendering](https://www.open3d.org/docs/latest/tutorial/visualization/cpu_rendering.html?utm_source=chatgpt.com); [Open3D/cpp/open3d/visualization/rendering/filament/FilamentEngine.cpp at main · isl-org/Open3D](https://github.com/isl-org/Open3D/blob/main/cpp/open3d/visualization/rendering/filament/FilamentEngine.cpp?utm_source=chatgpt.com)\]

---

**One more thing\:** Your multiprocessing setup uses `spawn`, so each worker starts a fresh Python interpreter. Make sure the environment variables are set before importing Open3D in the main module, as in the example above.

If the test in step 2 still shows the RTX 3080, send me that output. We should resolve Vulkan device selection before changing anything else in your rendering code.



---
Powered by [ChatGPT Exporter](https://www.chatgptexporter.com)