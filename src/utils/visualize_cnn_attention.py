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
