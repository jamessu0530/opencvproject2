#!/usr/bin/env python3
"""
產生兩張總覽圖（僅存檔、不跳視窗）：
  - Version 1：3 列（TestImage1～3）× 4 欄（原圖、k=1、k=5、k=10）＝ 12 格
  - Version 2：同上

需先執行 version1_depthwise.py、version2_y_channel.py。
"""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TEST_IMAGES = ["TestImage1.jpg", "TestImage2.jpg", "TestImage3.jpg"]
K_VALUES = [1, 5, 10]
COL_TITLES = ["Original", "k=1", "k=5", "k=10"]

OUT_V1 = Path("outputs_v1")
OUT_V2 = Path("outputs_v2")
OUT_CMP = Path("outputs_compare")


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_bgr(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    return cv2.imread(str(path))


def draw_grid(
    out_dir_proc: Path,
    filename_pattern: str,
    save_path: Path,
    suptitle: str,
) -> bool:
    """
    filename_pattern: e.g. "{stem}_v1_k{k}.png" — format with stem=, k=
    """
    fig, axes = plt.subplots(3, 4, figsize=(22, 14))
    fig.suptitle(suptitle, fontsize=16, y=1.02)

    ok = True
    for r, image_path in enumerate(TEST_IMAGES):
        p = Path(image_path)
        stem = p.stem
        orig = load_bgr(p)

        for c in range(4):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])

            if c == 0:
                if orig is None:
                    ax.text(0.5, 0.5, f"缺原圖\n{image_path}", ha="center", va="center", transform=ax.transAxes)
                    ok = False
                else:
                    ax.imshow(bgr_to_rgb(orig))
                if r == 0:
                    ax.set_title(COL_TITLES[0], fontsize=11)
                ax.set_ylabel(stem, fontsize=11, rotation=90, labelpad=20)
            else:
                k = K_VALUES[c - 1]
                proc_path = out_dir_proc / filename_pattern.format(stem=stem, k=k)
                proc = load_bgr(proc_path)
                if proc is None:
                    ax.text(
                        0.5,
                        0.5,
                        f"缺檔\n{proc_path.name}",
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                        fontsize=8,
                    )
                    ok = False
                else:
                    ax.imshow(bgr_to_rgb(proc))
                if r == 0:
                    ax.set_title(COL_TITLES[c], fontsize=11)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close()
    return ok


def main() -> None:
    v1_ok = draw_grid(
        OUT_V1,
        "{stem}_v1_k{k}.png",
        OUT_CMP / "version1_grid_12.png",
        "Version 1 (RGB depthwise): 3 test images × (Original + k=1,5,10)",
    )
    v2_ok = draw_grid(
        OUT_V2,
        "{stem}_v2_k{k}.png",
        OUT_CMP / "version2_grid_12.png",
        "Version 2 (Y channel): 3 test images × (Original + k=1,5,10)",
    )

    print(f"[OK] Version 1 總覽 -> {OUT_CMP / 'version1_grid_12.png'}")
    print(f"[OK] Version 2 總覽 -> {OUT_CMP / 'version2_grid_12.png'}")
    if not v1_ok:
        print("[WARN] Version 1 圖中有缺圖，請確認已跑 version1_depthwise.py")
    if not v2_ok:
        print("[WARN] Version 2 圖中有缺圖，請確認已跑 version2_y_channel.py")


if __name__ == "__main__":
    main()
