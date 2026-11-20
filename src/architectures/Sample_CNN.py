import torch


class CNN(torch.nn.Module):
    def __init__(self, num_classes, IMAGE_SIZE, kernel_size):

        conv_size = IMAGE_SIZE - kernel_size + 1
        pool_size = conv_size // 2
        super().__init__()
        self.model = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels=1, out_channels=32,
                            kernel_size=kernel_size),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2),
            torch.nn.Dropout(0.3),
            torch.nn.Flatten(),
            torch.nn.Linear(32 * pool_size * pool_size, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.model(x)
