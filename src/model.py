import torch
import torch.nn as nn


class AnimalCNN(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()

        # Pattern detectors: 3 blocks of convolution -> batchnorm -> ReLU -> pool
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),   # 1 channel in, 16 filters
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),                              # 128x216 -> 64x108

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),                              # -> 32x54

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),                              # -> 16x27
        )

        # Decision maker: summarise the patterns and score each animal
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),   # average each of the 64 maps to 1 number
            nn.Flatten(),              # shape (64, 1, 1) -> (64,)
            nn.Dropout(0.3),           # randomly switch off 30% during training
            nn.Linear(64, n_classes),  # 64 numbers in -> 10 scores out
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


if __name__ == "__main__":
    model = AnimalCNN()

    # A fake batch of 4 random "spectrograms" to test the shapes
    dummy = torch.randn(4, 1, 128, 216)
    out = model(dummy)

    print("Input shape: ", dummy.shape)
    print("Output shape:", out.shape)
    print("Number of weights:", sum(p.numel() for p in model.parameters()))