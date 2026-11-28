# Top N Predictions!

**User:** Anonymous  
**Created:** 11/24/2026 10:19:54  
**Updated:** 11/24/2026 10:20:22  
**Exported:** 11/28/2026 12:18:09  
**Link:** [https://chatgpt.com/c/6b05d549-db7c-83e8-aaff-9ef729e3fdb5](https://chatgpt.com/c/6b05d549-db7c-83e8-aaff-9ef729e3fdb5)  

## Prompt:
11/24/2026, 10:19:57 AM

make this return the top n predictions: def predict_image(model_path, image_path, IMAGE_SIZE):
    model = torch.load(model_path, map_location=device, weights_only=False)
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)

        predicted_class = outputs.argmax(dim=1).item()
        confidence = probabilities[0, predicted_class].item()

    return predicted_class, confidence

## Response:
11/24/2026, 10:19:58 AM · gpt-6

Use `torch.topk()` to get the top `n` classes and their corresponding probabilities. I'd also make `n` an optional parameter.

```python
def predict_image(model_path, image_path, IMAGE_SIZE, n=5):
    model = torch.load(model_path, map_location=device, weights_only=False)
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])

    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)

        top_probabilities, top_classes = torch.topk(
            probabilities[0],
            k=min(n, probabilities.shape[1])
        )

    return [
        (class_idx.item(), confidence.item())
        for class_idx, confidence in zip(top_classes, top_probabilities)
    ]
```

**Example usage\:**

```python
predictions = predict_image("model.pt", "test.png", IMAGE_SIZE, n=5)

for class_idx, confidence in predictions:
    print(f"Class: {class_idx}, Confidence: {confidence:.2%}")
```

Returns a list of `(class_index, confidence)` tuples, sorted from highest to lowest confidence.



---
Powered by [ChatGPT Exporter](https://www.chatgptexporter.com)