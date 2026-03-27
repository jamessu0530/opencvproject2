#!/usr/bin/env python3
import argparse

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms


class DepthwiseConvModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.depthwise_conv = nn.Conv2d(
            in_channels=3,
            out_channels=3,
            kernel_size=5,
            padding=2,
            groups=3,
            bias=False,
        )

    def forward(self, x, k):
        x1 = self.depthwise_conv(x)
        return x + k * (x - x1)


def get_gaussian_5x5():
    k = np.array(
        [
            [1, 4, 6, 4, 1],
            [4, 16, 24, 16, 4],
            [6, 24, 36, 24, 6],
            [4, 16, 24, 16, 4],
            [1, 4, 6, 4, 1],
        ],
        dtype=np.float32,
    ) / 256.0
    # depthwise conv weight shape: [3, 1, 5, 5]
    return torch.from_numpy(np.stack([k, k, k], axis=0)).unsqueeze(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="TestImage1.jpg")
    parser.add_argument("--k", type=float, default=0.5)
    parser.add_argument("--save", default="v1_result.png")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    transform = transforms.Compose([transforms.ToTensor()])
    img_tensor = transform(img).unsqueeze(0)

    model = DepthwiseConvModel().eval()
    with torch.no_grad():
        model.depthwise_conv.weight.copy_(get_gaussian_5x5())

    k_value = torch.tensor([[args.k]], dtype=torch.float32)
    with torch.no_grad():
        output = model(img_tensor, k_value)

    output_img = output.squeeze().permute(1, 2, 0).numpy()
    output_img = np.clip(output_img * 255, 0, 255).astype(np.uint8)

    cv2.imwrite(args.save, cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR))

    plt.figure(figsize=(8, 3))
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.axis(False)
    plt.title("Original")
    plt.subplot(1, 2, 2)
    plt.imshow(output_img)
    plt.axis(False)
    plt.title("Version 1 (Sharpened)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
