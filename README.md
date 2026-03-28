# Unsharp Masking with PyTorch Conv Layer

這份作業示範如何**故意使用深度學習框架中的 convolution layer**來做傳統影像銳化（不是用 OpenCV 一行函式）。

## 你會得到的內容

- `version1_depthwise.py`
  - 只含 Version 1（分開版）
- `version2_y_channel.py`
  - 只含 Version 2（分開版）
- `compare_outputs.py`
  - 產生兩張 **12 格總覽圖**（3 張測試圖 × 原圖與 k=1,5,10）：`version1_grid_12.png`、`version2_grid_12.png`（選用）
- `report_template.md`
  - 可直接填寫的報告架構

## 安裝

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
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

Version 1（`DepthwiseConvModel` 與老師範本相同；會用迴圈一次處理 `TestImage1/2/3.jpg`）：

```bash
python version1_depthwise.py
```

輸出目錄：`outputs_v1/`  
每張測試圖會對 **k = 1, 5, 10** 各存一檔，例如 `TestImage1_v1_k1.png`、`TestImage1_v1_k5.png`、`TestImage1_v1_k10.png`（只存檔，不跳出視窗）。

Version 2（`ColorSpaceTransformModel` 與老師範本相同；迴圈處理 `TestImage1/2/3.jpg`）：

```bash
python version2_y_channel.py
```

輸出目錄：`outputs_v2/`  
同樣對 **k = 1, 5, 10** 各存一檔，例如 `TestImage1_v2_k1.png` …（只存檔，不跳出視窗）。

## 12 格總覽圖（選用）

先跑完 Version 1、Version 2 產生 `outputs_v1/`、`outputs_v2/` 後：

```bash
python compare_outputs.py
```

會在 `outputs_compare/` 產生兩張 PNG：

- `version1_grid_12.png`：3 列（TestImage1～3）× 4 欄（Original、k=1、k=5、k=10）
- `version2_grid_12.png`：同上（Version 2 結果）
