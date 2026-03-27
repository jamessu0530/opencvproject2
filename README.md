# Unsharp Masking with PyTorch Conv Layer

這份作業示範如何**故意使用深度學習框架中的 convolution layer**來做傳統影像銳化（不是用 OpenCV 一行函式）。

## 你會得到的內容

- `version1_depthwise.py`
  - 只含 Version 1（分開版）
- `version2_y_channel.py`
  - 只含 Version 2（分開版）
- `report_template.md`
  - 可直接填寫的報告架構

## 安裝

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-pytorch.txt
```

## 準備測試圖

建立 `input_images/` 資料夾，放入至少 3 張圖片，例如：

```text
input_images/
  img1.jpg
  img2.jpg
  img3.png
```

## 方法對應作業要求

- **Version 1（RGB channel-wise）**  
  使用 `nn.Conv2d(in_channels=3, out_channels=3, groups=3)`，即 depthwise convolution。  
  每個 channel 各自卷積，不做通道混合。

- **Version 2（Y channel only）**  
  先 RGB→YUV，只對 Y 做卷積與 unsharp masking，U/V 保持不變，最後再轉回 RGB。

- **Kernel explicit, no training**  
  高斯模糊 kernel 直接手動寫入 `Conv2d.weight`，並設定 `requires_grad=False`，不做訓練。

## 分開執行版本（你要的）

Version 1：

```bash
python version1_depthwise.py --image TestImage1.jpg --k 0.5 --save v1_result.png
```

Version 2：

```bash
python version2_y_channel.py --image TestImage1.jpg --k 0.5 --save v2_result.png
```
