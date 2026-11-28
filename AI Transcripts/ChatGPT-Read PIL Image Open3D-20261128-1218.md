# Read PIL Image Open3D

**User:** Anonymous  
**Created:** 11/15/2026 13:06:18  
**Updated:** 11/15/2026 13:06:33  
**Exported:** 11/28/2026 12:18:54  
**Link:** [https://chatgpt.com/c/6afa1ec9-c76c-83e8-808f-36e1cbace68c](https://chatgpt.com/c/6afa1ec9-c76c-83e8-808f-36e1cbace68c)  

## Prompt:
11/15/2026, 1:06:26 PM

open3d read PIL image

## Response:
11/15/2026, 1:06:27 PM · gpt-6

Open3D can read images directly from a file, but if you already have a **PIL (Pillow) image**, convert it to a NumPy array first.

```python
import open3d as o3d
import numpy as np

# PIL image
img = Image.open("image.png").convert("RGB")

# Convert PIL -> Open3D Image
o3d_img = o3d.geometry.Image(np.array(img))

# Display
o3d.visualization.draw_geometries([o3d_img])
```

**Alternatively**, if you want to read an image directly from disk\:

```python
o3d_img = o3d.io.read_image("image.png")
```

Note: `draw_geometries()` is primarily for 3D geometry. To display a 2D image, use\:

```python
o3d.visualization.draw_geometries([o3d_img])
```

Or use Open3D's tensor visualization API for more advanced image display.



---
Powered by [ChatGPT Exporter](https://www.chatgptexporter.com)