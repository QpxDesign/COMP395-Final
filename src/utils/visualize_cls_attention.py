import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def visualize_cls_attention(
    img,
    attn_maps,
    num_patches_per_side=16,
    head_idx=None,
    layer_idx=-1
):
    """
    Visualize CLS-token attention from a transformer layer.

    img: Original PIL image or NumPy array.
    attn_maps: List of attention tensors, one per transformer layer.
    head_idx: Specific attention head, or None to average.
    layer_idx: Transformer layer to visualize (-1 = final layer).
    """

    # Select layer and first image in batch
    attention = attn_maps[layer_idx][0]

    if head_idx is not None:
        cls_attn = attention[head_idx, 0, 1:]
        title = f"Head {head_idx}"
    else:
        cls_attn = attention[:, 0, 1:].mean(dim=0)
        title = "Average (all heads)"

    cls_attn = cls_attn.detach().float().cpu().numpy()

    cls_attn = cls_attn.reshape(
        num_patches_per_side,
        num_patches_per_side
    )

    if isinstance(img, Image.Image):
        img = np.array(img)

    h, w = img.shape[:2]

    attn_resized = np.array(
        Image.fromarray(cls_attn).resize(
            (w, h),
            Image.Resampling.BILINEAR
        )
    )

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].imshow(img, cmap="gray")
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(cls_attn, cmap="inferno")
    axes[1].set_title(f"CLS Attention — {title}")
    axes[1].axis("off")

    axes[2].imshow(img, cmap="gray")
    axes[2].imshow(attn_resized, cmap="inferno", alpha=0.6)
    axes[2].set_title(f"Overlay — {title}")
    axes[2].axis("off")

    plt.tight_layout()
    plt.show()
