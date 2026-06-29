"""
图像校正 —— 模拟"扫描全能王"的功能。
检测纸张/画板边界，进行透视矫正和自动裁切。
用于在分析用户作品前进行规范化处理。
"""
import cv2
import numpy as np


def correct_perspective(image_bgr: np.ndarray) -> np.ndarray | None:
    """
    检测图像中的四边形区域（纸张/画板），进行透视矫正。

    处理流程:
    1. 转灰度 + 高斯模糊
    2. Canny 边缘检测
    3. 找最大四边形轮廓（近似为纸张）
    4. 透视变换 → 正视图
    5. 自动裁切白边

    Args:
        image_bgr: BGR 格式输入图像

    Returns:
        矫正后的 BGR 图像，或 None（未检测到纸张时返回原图）
    """
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # 1. 高斯模糊 + 自适应阈值 → 二值化
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # 使用自适应阈值，对光照不均友好
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )

    # 2. 找轮廓
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # 3. 找面积最大、近似四边形的轮廓
    best_quad = None
    max_area = 0
    img_area = w * h

    for cnt in contours:
        area = cv2.contourArea(cnt)
        # 过滤太小的轮廓和太大的轮廓（不太可能是纸张）
        if area < img_area * 0.1 or area > img_area * 0.95:
            continue

        # 轮廓近似
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        if len(approx) == 4 and area > max_area:
            max_area = area
            best_quad = approx

    if best_quad is None:
        # 尝试用最大轮廓的凸包作为四边形
        largest = max(contours, key=cv2.contourArea)
        peri = cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, 0.02 * peri, True)
        # 对不规则的凸包做最小外接矩形
        rect = cv2.minAreaRect(largest)
        best_quad = cv2.boxPoints(rect)
        best_quad = best_quad.astype(np.int32)

    # 4. 排序四个角点: 左上, 右上, 右下, 左下
    pts = best_quad.reshape(4, 2)
    ordered = _order_points(pts)

    # 5. 计算目标尺寸
    (tl, tr, br, bl) = ordered
    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    target_w = int(max(width_top, width_bottom))

    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)
    target_h = int(max(height_left, height_right))

    # 限制输出尺寸（避免太大）
    max_dim = 1200
    if max(target_w, target_h) > max_dim:
        scale = max_dim / max(target_w, target_h)
        target_w = int(target_w * scale)
        target_h = int(target_h * scale)

    # 6. 透视变换
    dst_pts = np.array([
        [0, 0],
        [target_w - 1, 0],
        [target_w - 1, target_h - 1],
        [0, target_h - 1],
    ], dtype=np.float32)

    src_pts = ordered.astype(np.float32)
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(image_bgr, M, (target_w, target_h))

    # 7. 裁切白边（用于二次优化）
    warped = _auto_crop_white_border(warped)

    return warped


def _order_points(pts: np.ndarray) -> np.ndarray:
    """
    将四个点排序为：左上、右上、右下、左下。
    """
    # 按 x+y 排序（最小 = 左上，最大 = 右下）
    s = pts.sum(axis=1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]

    # 按 y-x 排序（最小 = 右上，最大 = 左下）
    diff = np.diff(pts, axis=1)
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]

    return np.array([tl, tr, br, bl])


def _auto_crop_white_border(image_bgr: np.ndarray, threshold: int = 240, margin: int = 5) -> np.ndarray:
    """
    自动裁切图像周围的白色/浅色边框。
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)

    # 找非白色区域的边界
    coords = cv2.findNonZero(binary)
    if coords is None:
        return image_bgr  # 全是白的，不裁

    x, y, w, h = cv2.boundingRect(coords)

    # 加一点 margin
    x = max(0, x - margin)
    y = max(0, y - margin)
    w = min(image_bgr.shape[1] - x, w + 2 * margin)
    h = min(image_bgr.shape[0] - y, h + 2 * margin)

    return image_bgr[y:y+h, x:x+w]
