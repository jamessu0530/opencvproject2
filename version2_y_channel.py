import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

# Define the PyTorch Model
class ColorSpaceTransformModel(nn.Module):
    def __init__(self):
        super(ColorSpaceTransformModel, self).__init__()
        # RGB to YUV conversion (1x1 convolution)
        self.rgb2yuv = nn.Conv2d(3, 3, kernel_size=1, padding=0, bias=False)
        # Gaussian Blur (Depthwise 5x5 convolution)
        self.gaussian_blur = nn.Conv2d(1, 1, kernel_size=5, padding=2, bias=False)
        # YUV to RGB conversion (1x1 convolution)
        self.yuv2rgb = nn.Conv2d(3, 3, kernel_size=1, padding=0, bias=False)

    def forward(self, x, k):
        yuv = self.rgb2yuv(x)  # Convert RGB to YUV
        y_channel = yuv[:, :1, :, :]
        blurred_y = self.gaussian_blur(y_channel)  # Apply Gaussian Blur to Y channel
        enhanced_y = y_channel + (y_channel - blurred_y) * k  # Adjust Y channel
        yuv_transformed = torch.cat([enhanced_y, yuv[:, 1:, :, :]], dim=1)  # Recombine YUV channels
        output = self.yuv2rgb(yuv_transformed)  # Convert YUV back to RGB
        return output


# Initialize Model
model = ColorSpaceTransformModel()
model.eval()  # Set to evaluation mode

# 手動設定卷積核（作業要求：不訓練）
with torch.no_grad():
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
    model.rgb2yuv.weight.copy_(torch.from_numpy(rgb2yuv[:, :, None, None]))
    model.yuv2rgb.weight.copy_(torch.from_numpy(yuv2rgb[:, :, None, None]))
    model.gaussian_blur.weight.copy_(torch.from_numpy(g[None, None, :, :]))

# 三張測試圖（與 Version 1 一致）
TEST_IMAGES = ["TestImage1.jpg", "TestImage2.jpg", "TestImage3.jpg"]

# 與老師範例相同的 k 值
K_VALUES = [1.0, 5.0, 10.0]

transform = transforms.Compose([
    transforms.ToTensor()
])

out_dir = Path("outputs_v2")
out_dir.mkdir(parents=True, exist_ok=True)

for image_path in TEST_IMAGES:
    # Load Image
    img = cv2.imread(image_path)
    if img is None:
        print(f"[WARN] 讀不到檔案，略過: {image_path}")
        continue
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Convert image to tensor
    img_tensor = transform(img).unsqueeze(0)  # Add batch dimension

    stem = Path(image_path).stem

    for k in K_VALUES:
        k_value = torch.tensor([[k]], dtype=torch.float32)
        with torch.no_grad():
            output = model(img_tensor, k_value)

        output_img = output.squeeze().permute(1, 2, 0).numpy()
        output_img = np.clip(output_img * 255, 0, 255).astype(np.uint8)

        result_path = out_dir / f"{stem}_v2_k{int(k)}.png"
        cv2.imwrite(str(result_path), cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR))
        print(f"[OK] {image_path} k={k} -> {result_path}")

print(f"完成。共 {len(TEST_IMAGES)} 張測試圖 × {len(K_VALUES)} 種 k，輸出於 {out_dir}/（僅存檔，不跳視窗）")
