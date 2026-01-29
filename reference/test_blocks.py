import torch
from blocks import DepthwiseSeparable


def main():
    x = torch.randn(1, 32, 112, 112)
    block = DepthwiseSeparable(32, 64, stride=2).eval()

    with torch.no_grad():
        y = block(x)

    print("Input :", tuple(x.shape))
    print("Output:", tuple(y.shape))
    # Expected: (1, 64, 56, 56)

    assert y.shape == (1, 64, 56, 56), "Shape mismatch!"


if __name__ == "__main__":
    main()
