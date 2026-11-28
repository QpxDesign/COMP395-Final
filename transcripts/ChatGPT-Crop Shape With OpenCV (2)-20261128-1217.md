# Crop Shape With OpenCV (2)

**User:** Anonymous  
**Created:** 11/19/2026 19:32:02  
**Updated:** 11/28/2026 11:52:27  
**Exported:** 11/28/2026 12:17:09  
**Link:** [https://chatgpt.com/c/6affbf32-09e0-83e8-8e65-1fe898d2c93b](https://chatgpt.com/c/6affbf32-09e0-83e8-8e65-1fe898d2c93b)  

## Response:
11/19/2026, 7:30:12 PM · gpt-6-mini

Use `PIL` to load an image from a file, then apply the **same preprocessing as your training dataset** before passing it to the model.

```python
from PIL import Image
import torch
import torchvision.transforms as T

def load_test_image(path, image_size=128):
    img = Image.open(path).convert("L")

    # Resize while preserving aspect ratio
    img.thumbnail((1080, 1920))

    # Pad to square
    width, height = img.size
    side = max(width, height)

    padded = Image.new("L", (side, side), 0)
    padded.paste(img, ((side - width) // 2, (side - height) // 2))

    # Resize and normalize
    img = padded.resize((image_size, image_size))

    tensor = T.ToTensor()(img).unsqueeze(0)
    return tensor.to(device)

# Test
image_tensor = load_test_image("path/to/image.png", IMAGE_SIZE)

model.eval()
with torch.no_grad():
    logits = model(image_tensor)
    probabilities = torch.softmax(logits, dim=1)

predicted_class = probabilities.argmax(dim=1).item()

print("Predicted font:", dataset.classes[predicted_class])
print("Confidence:", probabilities[0, predicted_class].item())
```

To visualize the CNN's Grad-CAM results using that image\:

```python
img = Image.open("path/to/image.png").convert("L")

visualize_cnn_attention(
    model,
    img,
    image_tensor,
    target_layer=last_conv
)
```

Make sure `IMAGE_SIZE` matches the size used when training the model.

## Prompt:
11/19/2026, 7:32:01 PM

import torch

class CNN(torch.nn.Module):
    def __init__(self, num_classes, IMAGE_SIZE):
        super().__init__()
        self.model = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=1, out_channels=32,
                            kernel_size=5),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2),
            torch.nn.Dropout(0.3),
            torch.nn.Flatten(),
            torch.nn.Linear(32 * ((IMAGE_SIZE - 4) // 2) ** 2, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, num_classes),
            torch.nn.Softmax()
        )

    def forward(self, x):
        return self.model(x)

## Response:
11/19/2026, 7:32:05 PM · gpt-6-mini

Your CNN has only **one convolutional layer**, so use `model.model[0]` as the Grad-CAM target layer.

One important change first: remove the final `Softmax()` from your CNN. `CrossEntropyLoss` expects raw logits, and we can apply softmax separately when calculating prediction probabilities.

### 1\. Updated CNN

```python
import torch

class CNN(torch.nn.Module):
    def __init__(self, num_classes, IMAGE_SIZE):
        super().__init__()

        self.model = torch.nn.Sequential(
            torch.nn.Conv2d(1, 32, kernel_size=5),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2),
            torch.nn.Dropout(0.3),
            torch.nn.Flatten(),
            torch.nn.Linear(32 * ((IMAGE_SIZE - 4) // 2) ** 2, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.model(x)
```

### 2\. Grad-CAM visualization

This implementation captures the activations and gradients from your convolutional layer.

```python
import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2

def visualize_cnn_attention(model, img, image_tensor, class_names=None):
    model.eval()

    target_layer = model.model[0]

    activations = None
    gradients = None

    def forward_hook(module, input, output):
        nonlocal activations, gradients
        activations = output

        output.register_hook(
            lambda grad: setattr(
                visualize_cnn_attention,
                "_gradients",
                grad
            )
        )

    hook = target_layer.register_forward_hook(forward_hook)

    # Forward pass
    image_tensor = image_tensor.clone().detach().requires_grad_(True)
    logits = model(image_tensor)

    predicted_class = logits.argmax(dim=1).item()

    # Backward pass for predicted class
    model.zero_grad()
    logits[0, predicted_class].backward()

    gradients = visualize_cnn_attention._gradients

    hook.remove()

    # Grad-CAM
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = (weights * activations).sum(dim=1).squeeze()

    cam = torch.relu(cam).detach().cpu().numpy()
    cam = cam / (cam.max() + 1e-8)

    # Resize CAM to original image dimensions
    cam = cv2.resize(cam, img.size)

    original = np.array(img.convert("L"))

    heatmap = cv2.applyColorMap(
        np.uint8(255 * cam),
        cv2.COLORMAP_JET
    )
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = (
        0.5 * heatmap +
        0.5 * np.stack([original] * 3, axis=-1)
    ).astype(np.uint8)

    # Prediction
    probabilities = torch.softmax(logits, dim=1)[0]

    label = (
        class_names[predicted_class]
        if class_names else str(predicted_class)
    )

    print(f"Predicted font: {label}")
    print(f"Confidence: {probabilities[predicted_class].item():.2%}")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(original, cmap="gray")
    axes[0].set_title("Original")

    axes[1].imshow(cam, cmap="jet")
    axes[1].set_title("Grad-CAM")

    axes[2].imshow(overlay)
    axes[2].set_title(f"Prediction: {label}")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.show()
```

### 3\. Test with an image from disk

```python
from PIL import Image

path = "path/to/your/image.png"

img = Image.open(path).convert("L")
image_tensor = load_test_image(path, IMAGE_SIZE)

visualize_cnn_attention(
    model,
    img,
    image_tensor,
    class_names=dataset.classes
)
```

**Note\:** Grad-CAM shows which spatial regions contributed most to the predicted font classification. Since your CNN has only one convolutional layer, its heatmap will be relatively coarse (62×62 for a 128×128 input). A deeper CNN with additional convolutional layers could provide more useful visual explanations.

## Prompt:
11/19/2026, 7:33:38 PM

RuntimeError: slow_conv2d_forward_mps: input(device='cpu') and weight(device=mps:0')  must be on the same device

## Response:
11/19/2026, 7:33:43 PM · gpt-6-mini

Your model is on `mps`, but `image_tensor` is still on the CPU. Move the input to the same device as the model.

Update `load_test_image()` to\:

```python
def load_test_image(path, image_size=128):
    img = Image.open(path).convert("L")

    img.thumbnail((1080, 1920))

    width, height = img.size
    side = max(width, height)

    padded = Image.new("L", (side, side), 0)
    padded.paste(img, ((side - width) // 2, (side - height) // 2))

    img = padded.resize((image_size, image_size))

    tensor = T.ToTensor()(img).unsqueeze(0)

    device = next(model.parameters()).device
    return tensor.to(device)
```

Alternatively, immediately before calling your visualization function\:

```python
image_tensor = image_tensor.to(next(model.parameters()).device)
```

I'd recommend the second approach if you want `load_test_image()` to remain independent of your model.

**Important\:** Your Grad-CAM function should also use the model's device. This fixes the device mismatch without changing your CNN.

## Prompt:
11/19/2026, 7:36:36 PM

RuntimeError: linear(): input and weight.T shapes cannot be multiplied (64x123008 and 28800x128)

## Response:
11/19/2026, 7:36:40 PM · gpt-6-mini

This is an image-size mismatch between your CNN's input and its first `Linear` layer.

Your error shows\:

- Actual flattened input: `123008` features
- Expected by linear layer: `28800` features

Your CNN calculates the linear layer size using `IMAGE_SIZE`\:

```python
torch.nn.Linear(32 * ((IMAGE_SIZE - 4) // 2) ** 2, 128)
```

But the images being passed into the model are apparently a different size than the one used to initialize it.

### 1\. Check the dimensions

Print these immediately before inference or training\:

```python
print("Input shape:", image_tensor.shape)
print("Expected IMAGE_SIZE:", IMAGE_SIZE)
print("Linear input features:", model.model[5].in_features)
```

For a 128×128 image, the expected dimensions are\:

```text
Input shape: [1, 1, 128, 128]
Linear input features: 28800
```

### 2\. Make preprocessing consistent

Make sure your dataset and test images both produce exactly `IMAGE_SIZE × IMAGE_SIZE` tensors.

In your preprocessing function, explicitly resize\:

```python
img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
```

### 3\. More robust solution (recommended)

You can make the CNN independent of the input image dimensions by adding adaptive pooling\:

```python
import torch

class CNN(torch.nn.Module):
    def __init__(self, num_classes, IMAGE_SIZE):
        super().__init__()

        self.model = torch.nn.Sequential(
            torch.nn.Conv2d(1, 32, kernel_size=5),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2),
            torch.nn.AdaptiveAvgPool2d((15, 15)),
            torch.nn.Dropout(0.3),
            torch.nn.Flatten(),
            torch.nn.Linear(32 * 15 * 15, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.model(x)
```

This allows different input resolutions while keeping the fully connected layer's input size fixed.

**Important\:** If you change the architecture, you'll need to retrain the model. For your existing trained model, fix the input dimensions instead.

## Prompt:
11/19/2026, 7:38:06 PM

resize in dataloader (with tensor transform)

## Response:
11/19/2026, 7:38:09 PM · gpt-6-mini

Use `torchvision.transforms.Resize` in your dataset's transform pipeline. It works directly on tensors.

```python
from torchvision import transforms

self.transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ConvertImageDtype(torch.float32),
])
```

If you're using `torchvision.io.decode_image`, it already returns a tensor, so you can apply the transforms directly\:

```python
from torchvision.io import decode_image, ImageReadMode
from torchvision import transforms

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ConvertImageDtype(torch.float32),
])

img = decode_image(image_path)
img = transform(img)
```

If your decoded image is already grayscale, you can omit `Grayscale`\.

**Note\:** `ConvertImageDtype(torch.float32)` scales integer image values from `[0, 255]` to `[0, 1]`, so don't divide by 255 again.

## Prompt:
11/19/2026, 7:39:33 PM

Traceback (most recent call last):
  File "/Users/quinnpatwardhan/School/COMP 395/Final Project/src/model.py", line 213, in <module>
    predicted_class, probabilities = visualize_cnn_attention(
                                     ~~~~~~~~~~~~~~~~~~~~~~~^
        model=model,
        ^^^^^^^^^^^^
    ...<2 lines>...
        class_names=dataset.classes
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^
    )
    ^
  File "/Users/quinnpatwardhan/School/COMP 395/Final Project/src/utils/visualize_cnn_attention.py", line 31, in visualize_cnn_a
ttention
    logits = model(image_tensor)
  File "/Users/quinnpatwardhan/School/COMP 395/Final Project/.venv/lib/python3.13/site-packages/torch/nn/modules/module.py", li
ne 1787, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "/Users/quinnpatwardhan/School/COMP 395/Final Project/.venv/lib/python3.13/site-packages/torch/nn/modules/module.py", li
ne 1798, in _call_impl
    return forward_call(*args, **kwargs)
  File "/Users/quinnpatwardhan/School/COMP 395/Final Project/src/architectures/Sample_CNN.py", line 21, in forward
    return self.model(x)
           ~~~~~~~~~~^^^
  File "/Users/quinnpatwardhan/School/COMP 395/Final Project/.venv/lib/python3.13/site-packages/torch/nn/modules/module.py", li
ne 1787, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "/Users/quinnpatwardhan/School/COMP 395/Final Project/.venv/lib/python3.13/site-packages/torch/nn/modules/module.py", li
ne 1798, in _call_impl
    return forward_call(*args, **kwargs)
  File "/Users/quinnpatwardhan/School/COMP 395/Final Project/.venv/lib/python3.13/site-packages/torch/nn/modules/container.py",
 line 259, in forward
    input = module(input)
  File "/Users/quinnpatwardhan/School/COMP 395/Final Project/.venv/lib/python3.13/site-packages/torch/nn/modules/module.py", li
ne 1787, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "/Users/quinnpatwardhan/School/COMP 395/Final Project/.venv/lib/python3.13/site-packages/torch/nn/modules/module.py", li
ne 1798, in _call_impl
    return forward_call(*args, **kwargs)
  File "/Users/quinnpatwardhan/School/COMP 395/Final Project/.venv/lib/python3.13/site-packages/torch/nn/modules/linear.py", li
ne 134, in forward
    return F.linear(input, self.weight, self.bias)
           ~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
RuntimeError: linear(): input and weight.T shapes cannot be multiplied (1x123008 and 28800x128)
wandb: 
wandb: 🚀 View run 2026-11-19_0738pm at: https://forge.coreweave.com/wandb/qpatwardhan-occidental-college/Final%20Project/runs/
fudm6v6f
wandb: Find logs at: wandb/run-20261119_193842-fudm6v6f/logs

## Response:
11/19/2026, 7:39:35 PM · gpt-6-mini

The traceback confirms that your image is still reaching the CNN at the wrong resolution. The model expects 28,800 features after flattening, but receives 123,008.

Since you're using `torchvision.io.decode_image`, I'd explicitly resize the tensor **inside `__getitem__`**, before returning it to the DataLoader.

### 1\. Update your dataset

```python
from torchvision.io import decode_image
from torchvision.transforms import v2

class LetterFontDataset(Dataset):
    def __init__(self, ...):
        # Your existing initialization

        self.transform = v2.Compose([
            v2.Grayscale(num_output_channels=1),
            v2.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            v2.ToDtype(torch.float32, scale=True)
        ])

    def __getitem__(self, idx):
        img_path = self.img_labels.iloc[idx, 0]

        image = decode_image(img_path)
        image = self.transform(image)

        label = self.labels[idx]

        return image, label
```

Adapt the path and label retrieval to your existing dataset implementation.

### 2\. Fix your standalone test image too

Your `visualize_cnn_attention()` function should receive an image processed identically to your training images\:

```python
image_tensor = self.transform(decode_image(path)).unsqueeze(0)

device = next(model.parameters()).device
image_tensor = image_tensor.to(device)
```

### 3\. Verify before inference

Add this immediately before `logits = model(image_tensor)`\:

```python
print("Image shape:", image_tensor.shape)
print("Linear expects:", model.model[5].in_features)
```

For `IMAGE_SIZE = 30`, you should see\:

```text
Image shape: torch.Size([1, 1, 30, 30])
Linear expects: 123008  # No - this would indicate a different architecture
```

For your original CNN formula, the correct expected feature count is\:

$$
32 \times \left\lfloor\frac{IMAGE\_SIZE-4}{2}\right\rfloor^2
$$

For example, at `IMAGE_SIZE = 128`, that's 123,008 features, not 28,800.

**One important correction\:** Your error actually indicates that the model was initialized for `IMAGE_SIZE = 128` \(123,008 features), while its loaded linear layer expects 28,800 (the 96×96 configuration). Check that you're not loading a checkpoint trained with a different image size, or initializing the model with a different `IMAGE_SIZE` than the one used during training. Resizing the input alone won't fix that checkpoint mismatch.

## Prompt:
11/19/2026, 8:14:01 PM

I get this: RuntimeError: linear(): input and weight.T shapes cannot be multiplied (64x30752 and 28800x128)
 when I change  torch.nn.Conv2d(in_channels=1, out_channels=32,
                            kernel_size=5) to  torch.nn.Conv2d(in_channels=1, out_channels=32,
                            kernel_size=3),

## Response:
11/19/2026, 8:14:03 PM · gpt-6-mini

That's because changing the convolution kernel from `5×5` to `3×3` changes the spatial dimensions of the feature map, but your `Linear` layer still calculates its input size using the old formula.

Your original formula\:

```python
torch.nn.Linear(32 * ((IMAGE_SIZE - 4) // 2) ** 2, 128)
```

The `-4` accounts for a `5×5` convolution with no padding.

For a `3×3` convolution, change it to\:

```python
torch.nn.Linear(32 * ((IMAGE_SIZE - 2) // 2) ** 2, 128)
```

**Even better\:** Calculate the dimensions automatically so you don't have to update the formula whenever you change the convolution.

```python
self.model = torch.nn.Sequential(
    torch.nn.Conv2d(1, 32, kernel_size=3),
    torch.nn.ReLU(),
    torch.nn.MaxPool2d(kernel_size=2),
    torch.nn.Dropout(0.3),
    torch.nn.Flatten(),
    torch.nn.Linear(32 * ((IMAGE_SIZE - 2) // 2) ** 2, 128),
    torch.nn.ReLU(),
    torch.nn.Linear(128, num_classes)
)
```

For your current error, `30752` is the actual flattened size, while `28800` is what the linear layer expects.

**Important\:** If you're loading an existing checkpoint, changing the kernel size also changes the convolution weights' shape. You'll need to initialize and train a new model rather than load the old checkpoint.

## Prompt:
11/19/2026, 8:16:34 PM

RuntimeError: linear(): input and weight.T shapes cannot be multiplied (64x30752 and 28800x128)
 with class CNN(torch.nn.Module):
    def __init__(self, num_classes, IMAGE_SIZE, kernel_size):
        super().__init__()
        self.model = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=1, out_channels=32,
                            kernel_size=kernel_size),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2),
            torch.nn.Dropout(0.3),
            torch.nn.Flatten(),
            torch.nn.Linear(32 * ((IMAGE_SIZE - kernel_size-1) // 2) ** 2, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, num_classes),
            torch.nn.Softmax()
        )

    def forward(self, x):
        return self.model(x)

## Response:
11/19/2026, 8:16:35 PM · gpt-6-mini

Your formula is off by one, and you're also missing an important detail: `MaxPool2d` operates after the convolution.

For a convolution with no padding and stride 1\:

$$
\text{Conv output} = IMAGE\_SIZE - kernel\_size + 1
$$

Then max pooling with kernel size 2 and stride 2 gives\:

$$
\text{Output} = \left\lfloor\frac{IMAGE\_SIZE-kernel\_size+1}{2}\right\rfloor
$$

So your corrected model is\:

```python
import torch

class CNN(torch.nn.Module):
    def __init__(self, num_classes, IMAGE_SIZE, kernel_size):
        super().__init__()

        conv_size = IMAGE_SIZE - kernel_size + 1
        pool_size = conv_size // 2

        self.model = torch.nn.Sequential(
            torch.nn.Conv2d(
                in_channels=1,
                out_channels=32,
                kernel_size=kernel_size
            ),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2),
            torch.nn.Dropout(0.3),
            torch.nn.Flatten(),
            torch.nn.Linear(32 * pool_size * pool_size, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.model(x)
```

I also removed `Softmax()` because `CrossEntropyLoss` already handles the softmax operation internally. Apply softmax separately during inference\:

```python
probabilities = torch.softmax(model(image_tensor), dim=1)
```

**Even more robust\:** You can eliminate all manual dimension calculations using `nn.LazyLinear(128)` instead of `nn.Linear(...)`\. PyTorch will infer the input feature count on the first forward pass.

## Prompt:
11/19/2026, 8:27:49 PM

is there a data set of images (of like walls, benches, etc) that have projection references (like the things on arcades?) so I can add real images like posters to them

## Response:
11/19/2026, 8:27:50 PM · gpt-6-mini

> **Searched 8 websites**
>
> 
>
> Worked for a couple of seconds

Yes\! What you're describing is usually called **planar surface detection, homography estimation, or augmented reality (AR) poster placement**\.

You want photographs of real-world environments containing surfaces such as\:

- Walls with posters or empty poster frames
- Benches and tables
- Arcade cabinets and screens
- Billboards and bus shelters
- Doors, windows, signs, and other flat surfaces

Ideally, each image comes with the four corner coordinates of the surface, so you can use OpenCV's `cv2.getPerspectiveTransform()` and `cv2.warpPerspective()` to project your own poster onto it.

I found a few particularly relevant datasets.

## Best datasets to look at

[![Strategic creative agency | Fitzroy Amsterdam](https://images.openai.com/static-rsc-4/X0L3qLd8nr-C8UWUbfoh26i8X0qzJad6vXNKBIfNJmBx8X-oaAb7Jaj6eoQtyu_CJVPbX5MF9-rpYIgRFMGy_YUlBj-LPFRqodgkyurnBwTrmTsaJd0YmMOP5Fq6CbQuxZNzDIpHXgWNChGPaDrtu5EYRi1p5Kp13ai1K9t9zB1otIDF5Kx2vv5gqtoW3b9u?purpose=fullsize)](https://fitzroy.nl/work/fairphone-the-one-that-lasts)

**1\. AddArt Billboards**

(Best match)

- 744 street photographs.
- Four annotated corners per billboard.
- Surface masks and bounding boxes.
- Includes images without billboards.

This is almost exactly what you're describing. You can directly warp your own artwork onto the annotated billboard surfaces.

Hugging Face dataset · 2026

---

[![브런치](https://images.openai.com/static-rsc-4/tKbb-r54EOrn_lt_D5iMmajnknb4YLexXOUPcV9QFYKsXwxBeECHYQ9NGLS6yJNFAv95_WwTP_T4InENUqv4hvSnB1xFXypb7zDwi4y_nReIjzePXLbDVyo3SrBMadtQg3REs5o8Ha1_79fxW8LFi5C2R17ab7eaNiWXR1awpmVe7a4N3U4wjZ1PnnueNQvz?purpose=fullsize)](https://brunch.co.kr/%40smol/19)

**2\. Hannover Region Detector Evaluation Dataset**

- Includes a POSTERS sequence.
- Multiple viewpoints of poster-covered walls.
- Ground-truth homography matrices.
- High-resolution photographs.

Great for testing perspective correction and projection under different camera angles.

University of Hannover

---

[![CSSE | Free Full-Text | An Efficient Indoor Localization Based on Deep Attention Learning Model](https://images.openai.com/static-rsc-4/q0T12WxkyykEQlM-GRJzrIL12EM5nOo9GlXRG0v_e3WvmqXLNAYnKMkswBzNtgsEHbkg-twphqrDZVe-p4Yl__DKrwoRvMqfyEVVQiS7rkoJdj9cpbG0_rx3ONtELLdfL4hoSk6MT75MTddWq-rRCxOKQMuwWvg1qHPpsVRV4aQE3aJoayqoQ6ntIbSJlgzf?purpose=fullsize)](https://www.techscience.com/csse/v46n2/51677/html)

**3\. HVGA ATIS Corner Dataset**

- Seven sequences featuring four planar posters.
- Includes corner locations throughout the sequences.
- Includes realistic poster examples such as graffiti and artwork.

Useful if you want to experiment with tracking surfaces across video frames.

CVPR 2019 supplementary dataset

---

[![OpenDataLab  引领AI大模型时代的开放数据平台](https://images.openai.com/static-rsc-4/TI3y8pIbVE90y9hWFlQbU-K1OzwnAR7ZmY8Lt0z5Rf5hrSPgTkHTWbzG298Zv1Xko2A61t28FWsZ0NcdOanJvsptjRN23w4NBto1o1fwEfpogf7j3-SxO45KniuoBX4W7jXDFO2NvnO1Y2O4HKlThtWjcVGun7yzRytXGIvANUAAxW3YRefcK228uCE15xxF?purpose=fullsize)](https://opendatalab.com/OpenDataLab/HPatches)

**4\. HPatches Dataset**

- Planar scenes with varying viewpoints and illumination.
- Ground-truth homographies.
- Useful for testing image alignment and perspective transformations.

Less focused on everyday furniture, but useful for validating your projection pipeline.

## How I'd implement this

For your project, I'd start with AddArt Billboards. Its corner annotations mean you don't need to build a surface-detection model just to start projecting images.

The basic OpenCV process looks like this\:

```python
import cv2
import numpy as np

# Load background and poster
background = cv2.imread("scene.jpg")
poster = cv2.imread("poster.jpg")

# Four corners of the target surface
dst = np.float32([
    [250, 150],
    [600, 180],
    [590, 550],
    [240, 520]
])

h, w = poster.shape[:2]

src = np.float32([
    [0, 0],
    [w, 0],
    [w, h],
    [0, h]
])

# Calculate perspective transformation
H = cv2.getPerspectiveTransform(src, dst)

# Project poster into scene
warped = cv2.warpPerspective(
    poster, H,
    (background.shape[1], background.shape[0])
)

# Create mask and composite
mask = np.zeros(background.shape[:2], dtype=np.uint8)
cv2.fillConvexPoly(mask, dst.astype(np.int32), 255)

background[mask == 255] = warped[mask == 255]

cv2.imwrite("result.jpg", background)
```

[![Sprite Product Ads Poster Design :: Behance](https://images.openai.com/static-rsc-4/pqXveRQGNegxfCLhmzgtrxcxLi5_1Rt36dqWkD6DPrYJkmW4nweNe96cjRVOQFvavp3p9oIbdxVptdBrGG0cCOUWqGih02E3mj-DXyfKP5y2ySszG2ujYwUmQPp-Za2-l93PvO1aZahrrevJoYYUZV9eQeg_MSyN5Cx9fStNTCU545u5xGmya05K516N7fTF?purpose=fullsize)](https://www.behance.net/gallery/200062083/Sprite-Product-Ads-Poster-Design)

[![Urban street scene with blank poster on brick facade near sidewalk. Perfect mockup for promoting prints, ads, or visual content.](https://images.openai.com/static-rsc-4/avsb0_4wOEGSY8PtKWmCzlOjW2r_nEd3U9HJzznpNWTsDxoBTfTsRWQEhc0pnr9BRp0SXuTPV_EWMw9V2izG18wEiuWluhKkiqtoJsN69neZXhHJookUnzGUiLYq5lo1kiYWz9pnA9ycqghFZ4A_d_TsOaB2YIKYprU07mjfjF0Dr97Sql3LT_KqDBwJTcRP?purpose=fullsize)](https://media.gettyimages.com/id/2221055620/photo/urban-street-scene-with-blank-poster-on-brick-facade-near-sidewalk-perfect-mockup-for.jpg?b=1&c=UZSnqRQ1ldp0TFRvLWKNVbW-pSHHAnKnvRgxsr8AvBY%3D&k=20&s=612x612&w=0)

[![Jan Kruse: Ausstellung | giraffentoast Gallery](https://images.openai.com/static-rsc-4/aypZM03iKdHFS9LDZzVs2KXjk8oQWHC95McuNuMk_XN9t3HKdeHW_SUewJNmdEccYelR1tRgjyjzD4t7uON17RQx6TYXq_u4xtSCERPgkygrz0Q4SwUIuVwk4SkXIjQ8g9IVa6C_BqLS8W3etjX3CpWPbCWlyT0r-gU13YPZ8LZvpiIV7cE0zyZE5FLSROtg?purpose=fullsize)](https://www.giraffentoast.de/de/projekt/jan-kruse)

[![Bus Shelters | JCDecaux Image](https://images.openai.com/static-rsc-4/X6zX_hCJXLSkxi0nfuMqIhBqw1zh32nTDdaym91FHA2b5z8-9rOKXMN5X5GnjMVZ56Vi4WH3bnx0DBadS2fJFl_Keje2DpbqYItmRdRSB9LuI2Dyftqh5aoEtCOGW4KjDIZ09heLFeEAJwcyuJGp-E6gJGPfBsUaIBjMf7Gzskb7MDlqC8vQ3hu-SxeaCFzk?purpose=fullsize)](https://www.jcdecaux.bg/en/bus-shelters)

[![All – Urban Poster Mockup](https://images.openai.com/static-rsc-4/3vhLzxdM6nlbgluPz39tciDINduQ7Fbz1zsPGg-2lD8zuwhrTumdLS1drY5vUYqeADjFZbjmH81EU27Gg905B5XmvoYGJpS96-wD2mDgcM-Xh8DR6nJ5srXTmEW2vcjy1bFzeWcMHF3ay92JzDFUkOjiKQzXZAhCFrqX0p8lXB3ZZ7_IqYOGZP27KnnPrBKO?purpose=fullsize)](https://urbanpostermockup.com/collections/all)

[![電影海報×擴增實境×資訊設計 :: Behance](https://images.openai.com/static-rsc-4/uvhFvNai2eN9wIL3xhhWaiwN9x1NsBU6tgiGSKCXNqNnLiGW1-mYdCINz4DbnPmBQwXIH2XER4SQoiwuMdXiitDQ1qER1_sLB8aQJ5T3ZCZBQyreCv4b0HlOSz2th4J-jixsXZxBt_bK3gcsJJW4Hoc54uJzPV5PgDryNSQzTGTk9eWniovOQPwaTpV71Af5?purpose=fullsize)](https://www.behance.net/gallery/145547741/_)

[![McDonald's: Bus stop • Ads of the World™ | Part of The Clio Network](https://images.openai.com/static-rsc-4/cv0LsfA6xchLPK-dVEF5AaLEbR8bB_FzKIU2xOaWcZ1Fp5_rcfUNogbl1-Fs5-hooDbF-PL5ry1ZebRzCpB2yhGqTLN_JeFKMb4HC3gSJgo-TfMUsrgdZimbSaSIIsaM9EU9I063o_dQHQK9vk5pLQjpT6mzGxAgHSSPrfOE8e9E_rufEEbsk4NTu1rpC_1R?purpose=fullsize)](https://www.adsoftheworld.com/campaigns/bus-stop-0d8429d6-390b-4ccb-8c2a-d22f985f000e)

[![🍦 OOH Best of the Week: “At Last!”: Cornetto’s outdoor campaign welcoming the summer in Turkey, with the season’s anticipated moments viewed through a Cornetto cone telescope: The first flip-flops… | Creative Crowd Recruitment](https://images.openai.com/static-rsc-4/kiVozD7dwTrmZnVokX_Gnv-_JMScvaRItIgmh91QDqaDZ8gRyaxfhucjUx5eL6HgN_HUQtbM4Y9p7p8v9lkn7eGdFLCtFa8iQgqoG6zEQ8L0utZVzij-txN94K6A4Gl9Z12k6xTlWFMKSvtKJId2liQ-g01GkF0Ck__ZS_JX8cZn4N7R_eiFq_sRxcqDQyiY?purpose=fullsize)](https://www.linkedin.com/posts/creative-crowd-recruitment_ooh-best-of-the-week-at-last-cornetto-activity-7336327236880375808-0YS_)

[![Collective AR during ADE](https://images.openai.com/static-rsc-4/l0bxabG8Vu4G9nvw8uo5t3_3Zwm8dtDGaDOCaFItU0U4Ilsk_2FgRKKxGQBU5NWEWT7mMqW051kSdyPm9nQn-P1N3Q895m7n-RGKUPUiX78aWuQFJuG0-QCLukOHSIljLnmZT8-cHGvx9pjzEizQ5LAtkgus-JkSj7CgPmUkDp199e-8wpzxjqBLu5b4sZIO?purpose=fullsize)](https://www.openculturetech.com/post/collective-ar-during-ade)

[![Best Free Mockups For Download on Pixelbuddha - Page 7](https://images.openai.com/static-rsc-4/jkcBoRp40wwWvQVtvBEX5qMnC5uABiMDY58sGPAtQi6_4Czh4lO5DP6UvkqjQOuOICSA3NYFCMdb2lGwqTIFd7vAijxvfeh5v5hrjM2czP0_4FKhoNunmTD_fqWa5Z496Of-14kO-Hjnh2fIBSQ03hHEFeEhBnFc1Mmsp_OufPQAcaqZ4L4OVUaeOH8TGz4Y?purpose=fullsize)](https://pixelbuddha.net/mockups?page=7)

## One important distinction

For walls, billboards, screens, and arcade cabinet displays, homography works very well because these are approximately planar surfaces.

For benches, however, you'll generally need separate surfaces (seat, backrest, etc.) or 3D geometry. A single homography won't correctly project onto a curved or nonplanar object.

**My recommendation\:** Start with AddArt for the projection pipeline, then collect your own photos of benches, arcade machines, and furniture and annotate their planar surfaces. That gives you a much broader dataset for the kinds of scenes you're envisioning.

## Prompt:
11/22/2026, 10:29:04 AM

<PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=1024x768 at 0x11B46E650>
 to cv2

## Response:
11/22/2026, 10:29:09 AM · gpt-6

Convert the PIL image to a NumPy array, then convert RGB to BGR (OpenCV's default color format)\:

```python
import cv2
import numpy as np

cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
```

If you already have a PIL image\:

```python
cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
```

You can now use `cv_img` with OpenCV functions like `cv2.imshow()`, `cv2.warpPerspective()`, and `cv2.imwrite()`\.

## Prompt:
11/22/2026, 10:48:54 AM

get bounding box of 'warped'

## Response:
11/22/2026, 10:49:07 AM · gpt-6

Since `warped` has a black background outside the projected poster, you can find its bounding box using a threshold\:

```python
gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

coords = cv2.findNonZero(
    cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)[1]
)

x, y, w, h = cv2.boundingRect(coords)

print(f"x={x}, y={y}, width={w}, height={h}")
```

**Better approach\:** Since you already have the four destination corners (`dst`\), calculate the bounding box directly\:

```python
x, y, w, h = cv2.boundingRect(dst.astype(np.int32))
```

This second approach is more reliable because it doesn't depend on the poster's pixel colors.

## Prompt:
11/22/2026, 10:49:23 AM

i.e. the bounding box of just my image once it's warped

## Response:
11/22/2026, 10:49:35 AM · gpt-6

Use the non-black pixels in `warped` to find the bounding box of the projected poster itself\:

```python
# Create mask of pixels belonging to the warped image
mask = np.any(warped != 0, axis=2).astype(np.uint8)

# Find bounding box
ys, xs = np.where(mask > 0)

x_min, x_max = xs.min(), xs.max()
y_min, y_max = ys.min(), ys.max()

bbox = (x_min, y_min, x_max - x_min, y_max - y_min)

print("Bounding box:", bbox)
```

Or crop it directly\:

```python
cropped = warped[y_min:y_max+1, x_min:x_max+1]
```

**Important\:** This assumes the warped image has a black background outside the poster. If your actual poster contains black pixels, use a separate mask warped from an all-white image instead, which gives you the exact projected boundary regardless of poster content.



---
Powered by [ChatGPT Exporter](https://www.chatgptexporter.com)