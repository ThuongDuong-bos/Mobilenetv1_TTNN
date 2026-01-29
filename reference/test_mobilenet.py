import torch
from mobilenet_v1 import MobileNetV1


def main():
    model = MobileNetV1(num_classes=1000).eval()

    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        y = model(x)

    print("Input shape :", tuple(x.shape))
    print("Output shape:", tuple(y.shape))

    assert y.shape == (1, 1000), "Output shape mismatch!"
    print("MobileNetV1 forward OK")


if __name__ == "__main__":
    main()
