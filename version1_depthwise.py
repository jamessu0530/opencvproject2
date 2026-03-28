import torch
import torch.nn as nn
import torchvision.transforms as transforms
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

# Define Depthwise Convolution Model
class DepthwiseConvModel(nn.Module):
    def __init__(self):
        super(DepthwiseConvModel, self).__init__()
        self.depthwise_conv = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=5, padding=2, groups=3, bias=False)

    def forward(self, x, k):
        x1 = self.depthwise_conv(x)  # Apply depthwise convolution
        return x + k * (x - x1)  # Apply the transformation


# 三張測試圖（作業要求）
TEST_IMAGES = ["TestImage1.jpg", "TestImage2.jpg", "TestImage3.jpg"]

# 與老師範例相同的 k 值（觀察銳化強度）
K_VALUES = [1.0, 5.0, 10.0]

# Initialize Model（只做一次，權重也只設一次）
model = DepthwiseConvModel()
model.eval()  # Set to evaluation mode

# set Gaussian weights to depthwise_conv
with torch.no_grad():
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
    model.depthwise_conv.weight.copy_(torch.from_numpy(np.stack([g, g, g], axis=0)).unsqueeze(1))

transform = transforms.Compose([
    transforms.ToTensor()
])

out_dir = Path("outputs_v1")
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

        result_path = out_dir / f"{stem}_v1_k{int(k)}.png"
        cv2.imwrite(str(result_path), cv2.cvtColor(output_img, cv2.COLOR_RGB2BGR))
        print(f"[OK] {image_path} k={k} -> {result_path}")

print(f"完成。共 {len(TEST_IMAGES)} 張測試圖 × {len(K_VALUES)} 種 k，輸出於 {out_dir}/（僅存檔，不跳視窗）")
