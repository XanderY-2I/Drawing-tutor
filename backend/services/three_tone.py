"""
三色阶图生成 —— 使用多级 Otsu 阈值将图像分割为黑/灰/白三个明暗层次。
对应绘画中的暗部、中间调、亮部。
"""
import cv2
import numpy as np

# 三个色阶值
DARK_VAL = 45
MID_VAL = 145
LIGHT_VAL = 240


def generate_three_tone(image_bgr: np.ndarray, return_mask: bool = False) -> np.ndarray | tuple:
    """
    将输入图像归纳为三个明暗层次（暗部/灰面/亮部）。

    算法:
    1. 转灰度 + 双边滤波（保边平滑）
    2. 多级 Otsu 找到两个分割阈值
    3. 按阈值分为暗/灰/亮 3 类
    4. 移除孤立小块噪点
    5. 强化明暗交界线

    Args:
        image_bgr: BGR 格式输入图像
        return_mask: 如果为 True，返回 (图像, masks_dict)

    Returns:
        三色阶图 (BGR)，或 (三色阶图, masks_dict)
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    # 1. 双边滤波 —— 保留结构边缘，平滑纹理噪声
    filtered = cv2.bilateralFilter(gray, d=21, sigmaColor=100, sigmaSpace=100)
    filtered = cv2.bilateralFilter(filtered, d=15, sigmaColor=80, sigmaSpace=80)

    # 2. 多级 Otsu
    t_low, t_high = _multi_otsu(filtered)

    # 3. 像素分类
    result = np.full_like(filtered, MID_VAL, dtype=np.uint8)
    result[filtered < t_low] = DARK_VAL
    result[filtered >= t_high] = LIGHT_VAL

    # 4. 移除小碎块
    result = _clean_speckles(result, h, w)

    # 5. 强化明暗交界线
    result = _reinforce_boundaries(result)

    # 6. 边缘轻微抗锯齿（仅交界处，保持色阶纯度）
    result = _edge_antialias(result)

    output = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

    if return_mask:
        masks = {
            'dark': result < 85,
            'mid': (result >= 85) & (result < 190),
            'light': result >= 190,
        }
        return output, masks

    return output


def _multi_otsu(gray: np.ndarray) -> tuple:
    """多级 Otsu 阈值分割，返回 (t_dark_mid, t_mid_light)"""
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist = hist / hist.sum()

    # 一级 Otsu → 全局二分
    t1 = _otsu_from_hist(hist, 0, 256) or 128

    # 在暗区和亮区分别做 Otsu → 两个分割点
    t_dark = _otsu_from_hist(hist, 0, t1) or max(t1 // 2, 20)
    t_light = _otsu_from_hist(hist, t1 + 1, 256) or min(t1 + (255 - t1) // 2, 235)

    t_low = min(t_dark, t_light)
    t_high = max(t_dark, t_light)

    # 保证至少 25 的间距（有意义的三阶）
    if t_high - t_low < 25:
        mid = (t_low + t_high) // 2
        t_low = max(20, mid - 20)
        t_high = min(235, mid + 20)

    return t_low, t_high


def _otsu_from_hist(hist: np.ndarray, start: int, end: int) -> int | None:
    """在直方图 [start, end) 范围内找 Otsu 阈值"""
    segment = hist[start:end]
    total = segment.sum()
    if total < 0.001:
        return None

    sum_all = np.sum(np.arange(start, end) * segment)
    sum_b = 0.0
    w_b = 0.0
    max_var = 0.0
    best_t = None

    for t in range(start, end):
        idx = t - start
        w_b += segment[idx]
        if w_b <= 0 or w_b >= total:
            continue
        sum_b += t * segment[idx]

        w_f = total - w_b
        sum_f = sum_all - sum_b
        m_b = sum_b / w_b
        m_f = sum_f / w_f
        var_between = w_b * w_f * (m_b - m_f) ** 2

        if var_between > max_var:
            max_var = var_between
            best_t = t

    return best_t


def _clean_speckles(img: np.ndarray, h: int, w: int) -> np.ndarray:
    """
    移除孤立小色块。
    对三种色阶分别做连通域分析，面积太小的合并到相邻最大的色阶。
    """
    min_area = max((w * h) * 0.001, 150)
    out = img.copy()

    for val in [DARK_VAL, MID_VAL, LIGHT_VAL]:
        binary = (img == val).astype(np.uint8) * 255
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )

        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                # 获取这个小块的 mask
                speck_mask = labels == i
                # 找到周围的"主流"色阶值并替换
                replacement = _find_surrounding_mode(img, speck_mask)
                out[speck_mask] = replacement

    return out


def _find_surrounding_mode(img: np.ndarray, mask: np.ndarray) -> int:
    """
    找到 mask 周围（膨胀后的环）中出现最多的值。
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilated = cv2.dilate(mask.astype(np.uint8), kernel, iterations=2)
    ring = dilated.astype(bool) & (~mask)

    if ring.sum() == 0:
        return MID_VAL  # 默认灰

    surrounding = img[ring]
    vals, counts = np.unique(surrounding, return_counts=True)
    return int(vals[np.argmax(counts)])


def _reinforce_boundaries(img: np.ndarray) -> np.ndarray:
    """
    在色阶交界处加深线条，强化明暗交界线。
    """
    # 找色阶之间的边界
    dark_bin = (img == DARK_VAL).astype(np.uint8)
    mid_bin = (img == MID_VAL).astype(np.uint8)
    light_bin = (img == LIGHT_VAL).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    boundaries = np.zeros_like(img, dtype=bool)

    # 膨胀后取交集 = 交界线
    for a, b in [(dark_bin, mid_bin), (mid_bin, light_bin)]:
        a_d = cv2.dilate(a, kernel, iterations=1)
        b_d = cv2.dilate(b, kernel, iterations=1)
        boundaries |= (a_d & b_d).astype(bool)

    out = img.astype(np.int16)
    out[boundaries] = np.clip(out[boundaries] - 25, 0, 255)
    return np.clip(out, 0, 255).astype(np.uint8)


def _edge_antialias(img: np.ndarray) -> np.ndarray:
    """
    仅在色块交界处做局部模糊抗锯齿，其余区域保持纯色。
    """
    dark_bin = (img == DARK_VAL).astype(np.uint8) * 255
    mid_bin = (img == MID_VAL).astype(np.uint8) * 255
    light_bin = (img == LIGHT_VAL).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    boundary_zone = np.zeros_like(img, dtype=np.uint8)

    pairs = [(dark_bin, mid_bin), (mid_bin, light_bin), (dark_bin, light_bin)]
    for a, b in pairs:
        a_d = cv2.dilate(a, kernel, iterations=1)
        b_d = cv2.dilate(b, kernel, iterations=1)
        boundary_zone[(a_d > 0) & (b_d > 0)] = 255

    if boundary_zone.sum() == 0:
        return img

    blurred = cv2.GaussianBlur(img.astype(np.float32), (5, 5), 1.5)
    out = img.astype(np.float32)
    mask_3d = boundary_zone > 0
    out[mask_3d] = blurred[mask_3d]
    return np.clip(np.round(out), 0, 255).astype(np.uint8)
