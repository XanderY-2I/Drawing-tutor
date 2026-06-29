"""
灰度素描图生成 —— 生成高对比度的素描参考图。
模拟画家在素描时看到的大块明暗关系。
"""
import cv2
import numpy as np


def generate_grayscale_sketch(image_bgr: np.ndarray) -> np.ndarray:
    """
    生成高对比灰度素描参考图。

    处理流程:
    1. 转灰度
    2. CLAHE 自适应直方图均衡 → 提升局部对比度
    3. 高斯模糊 → 柔化，模拟素描的过渡感
    4. 锐化 → 强化结构边缘
    5. 增强对比度 → 压暗暗部，提亮亮部

    Args:
        image_bgr: BGR 格式输入图像

    Returns:
        高对比灰度素描参考图 (BGR 三通道)
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # 1. CLAHE 自适应直方图均衡 —— 局部对比度增强
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # 2. 高斯模糊 —— 模拟素描铅笔的柔和过渡
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 1.0)

    # 3. 锐化 —— 用 unsharp masking 强化结构边缘
    #   sharpened = original + amount * (original - blurred)
    amount = 0.8
    sharpened = cv2.addWeighted(enhanced, 1.0 + amount, blurred, -amount, 0)

    # 4. 全局对比度拉伸 —— 用百分位裁剪
    low_percentile = 3
    high_percentile = 97
    low_val = np.percentile(sharpened, low_percentile)
    high_val = np.percentile(sharpened, high_percentile)
    stretched = np.clip((sharpened - low_val) * 255.0 / (high_val - low_val), 0, 255).astype(np.uint8)

    # 5. Gamma 校正 —— 微调中间调（gamma > 1 压暗中间调，更像素描）
    gamma = 1.1
    gamma_corrected = np.power(stretched / 255.0, gamma) * 255.0
    gamma_corrected = gamma_corrected.astype(np.uint8)

    return cv2.cvtColor(gamma_corrected, cv2.COLOR_GRAY2BGR)
