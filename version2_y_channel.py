#!/usr/bin/env python3
import argparse

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms


class ColorSpaceTransformModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb2yuv = nn.Conv2d(3, 3, kernel_size=1, padding=0, bias=False)
        self.gaussian_blur = nn.Conv2d(1, 1, kernel_size=5, padding=2, bias=False)
        self.yuv2rgb = nn.Conv2d(3, 3, kernel_size=1, padding=0, bias=False)

    def forward(self, x, k):
        yuv = self.rgb2yuv(x)
        y_channel = yuv[:, :1, :, :]
        blurred_y = self.gaussian_blur(y_channel)
        enhanced_y = y_channel + (y_channel - blurred_y) * k
        yuv_transformed = torch.cat([enhanced_y, yuv[:, 1:, :, :]], dim=1)
        output = self.yuv2rgb(yuv_transformed)
        return output


def init_weights(model: ColorSpaceTransformModel):
    rgb2yuv = np.array(
        [
            [0.29900, 0.58700, 0.11400],
            [-0.14713, -0.28886, 0.43600],
            [0.61500, -0.51499, -0.10001],
        ],
        dtype=np.float32,
    )
    yuv2rgb = np.array(
        [
            [1.00000, 0.00000, 1.13983],
            [1.00000, -0.39465, -0.58060],
            [1.00000, 2.03211, 0.00000],
        ],
        dtype=np.float32,
    )
    g = np.array(
        [
            [1, 4, 6, 4, 1],
            [4, 16, 24, 16, 4],
            [6, 24, 36, 24, 6],
            [4, 16, 24, 16, 4],
            [1, 4, 6, 4, 1],
        ],
        dtype=np.float32,
    ) / 256.0

    with torch.no_grad():
        model.rgb2yuv.weight.copy_(torch.from_numpy(rgb2yuv[:, :, None, None]))
        model.yuv2rgb.weight.copy_(torch.from_numpy(yuv2rgb[:, :, None, None]))
        model.gaussian_blur.weight.copy_(torch.from_numpy(g[None, None, :, :]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="TestImage1.jpg")
    parser.add_argument("--k", type=float, default=0.5)
    parser.add_argument("--save", default="v2_result.png")
    args = parser.parse_args()

    model = ColorSpaceTransformModel().eval()
    init_weights(model)

    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    transform = transforms.Compose([transforms.ToTensor()])
    img_tensor = transform(img).unsqueeze(0)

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
    plt.title("Version 2 (Y-channel Sharpened)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
