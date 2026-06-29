"""
线稿图生成 —— 结合 dlib 关键点轮廓 + XDoG 边缘提取。
直接绘制脸部轮廓、五官轮廓、发际线，适合临摹。
"""
import cv2
import numpy as np
from .face_detection import (
    get_face_landmarks, landmark_to_pixel,
    FACE_OVAL, LEFT_EYE, RIGHT_EYE,
    LEFT_EYEBROW, RIGHT_EYEBROW,
    LIPS_OUTER, NOSE_BRIDGE, NOSE_BOTTOM,
    CHIN, LEFT_EYEBROW_MID, RIGHT_EYEBROW_MID,
)


def generate_line_art(image_bgr: np.ndarray) -> np.ndarray:
    """
    生成线稿图 —— 优先使用人脸关键点绘制精准轮廓线，
    辅助使用 XDoG 边缘检测提取头发等非面部细节。

    Args:
        image_bgr: BGR 格式输入图像

    Returns:
        白底黑线的线稿图 (BGR 三通道)
    """
    h, w = image_bgr.shape[:2]

    # 创建白色画布
    canvas = np.ones((h, w), dtype=np.uint8) * 255

    # 1. 使用 dlib 人脸关键点绘制五官轮廓
    face_result = get_face_landmarks(image_bgr)
    has_face = face_result is not None and face_result[0] is not None

    if has_face:
        landmarks, _, _ = face_result
        _draw_landmark_lines(canvas, landmarks, w, h)
    else:
        # 未检测到人脸时，回退到纯 XDoG 边缘提取
        pass

    # 2. XDoG 边缘提取 —— 用于补充头发、衣物等非面部轮廓
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    # XDoG (Extended Difference of Gaussians)
    sigma1 = 0.5
    sigma2 = sigma1 * 1.6
    g1 = cv2.GaussianBlur(gray, (0, 0), sigma1)
    g2 = cv2.GaussianBlur(gray, (0, 0), sigma2)
    dog = g1 - g2

    # 归一化 DoG 到 0-255
    dog = (dog - dog.min()) / max(dog.max() - dog.min(), 1) * 255

    # 阈值化（tau 控制灵敏度）
    tau = 15  # 降低 = 更多线条
    _, xdog_edges = cv2.threshold(dog.astype(np.uint8), tau, 255, cv2.THRESH_BINARY)

    # 反色：白底黑线
    xdog_edges = 255 - xdog_edges

    # 形态学清理
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    xdog_edges = cv2.morphologyEx(xdog_edges, cv2.MORPH_OPEN, kernel)
    xdog_edges = cv2.morphologyEx(xdog_edges, cv2.MORPH_CLOSE, kernel)

    # 3. 合成：关键点轮廓（深黑） + XDoG 边缘（浅黑 → 头发细节）
    # 关键点轮廓已经画在 canvas 上（黑色=0）
    # 将 XDoG 边缘叠加到 canvas（灰度过渡，不覆盖已有的关键点轮廓）
    xdog_edges = cv2.GaussianBlur(xdog_edges, (3, 3), 0.8)

    # 合并：取两者中较暗的（关键点轮廓更深）
    combined = np.minimum(canvas, xdog_edges)

    # 轻微锐化让线条更清晰
    kernel_sharpen = np.array([[-1, -1, -1],
                                [-1,  9, -1],
                                [-1, -1, -1]]) / 1.0
    combined = cv2.filter2D(combined, -1, kernel_sharpen)
    combined = np.clip(combined, 0, 255).astype(np.uint8)

    return cv2.cvtColor(combined, cv2.COLOR_GRAY2BGR)


def _draw_landmark_lines(canvas, landmarks, w, h):
    """在画布上绘制人脸关键点轮廓线"""

    # --- 脸部轮廓（粗线）---
    _draw_polyline(canvas, landmarks, FACE_OVAL, w, h,
                   color=0, thickness=3, closed=False)

    # --- 五官轮廓（中粗线）---
    for indices in [LEFT_EYE, RIGHT_EYE]:
        _draw_polyline(canvas, landmarks, indices, w, h,
                       color=30, thickness=2, closed=True)

    for indices in [LEFT_EYEBROW, RIGHT_EYEBROW]:
        _draw_polyline(canvas, landmarks, indices, w, h,
                       color=20, thickness=2, closed=False)

    _draw_polyline(canvas, landmarks, LIPS_OUTER, w, h,
                   color=40, thickness=2, closed=True)

    # --- 鼻子（细线，轻触感）---
    _draw_polyline(canvas, landmarks, NOSE_BRIDGE, w, h,
                   color=80, thickness=1, closed=False)
    _draw_polyline(canvas, landmarks, NOSE_BOTTOM, w, h,
                   color=80, thickness=1, closed=False)

    # --- 发际线（估算）---
    brow_left = landmark_to_pixel(landmarks[LEFT_EYEBROW_MID], w, h)
    brow_right = landmark_to_pixel(landmarks[RIGHT_EYEBROW_MID], w, h)
    chin = landmark_to_pixel(landmarks[CHIN], w, h)
    brow_y = (brow_left[1] + brow_right[1]) / 2
    chin_y = chin[1]
    face_est = chin_y - brow_y
    hairline_y = max(0, int(brow_y - face_est))

    # 用最上方轮廓点近似发际线位置
    top_pts = [landmark_to_pixel(landmarks[i], w, h) for i in [0, 1, 15, 16]]
    top_left_x = min(p[0] for p in top_pts)
    top_right_x = max(p[0] for p in top_pts)
    mid_x = landmark_to_pixel(landmarks[8], w, h)[0]

    # 发际线弧线
    hairline_pts = np.array([
        [top_left_x, hairline_y + 15],
        [mid_x - 30, hairline_y],
        [mid_x, hairline_y - 5],
        [mid_x + 30, hairline_y],
        [top_right_x, hairline_y + 15],
    ], np.int32)
    cv2.polylines(canvas, [hairline_pts], isClosed=False, color=50, thickness=2, lineType=cv2.LINE_AA)


def _draw_polyline(canvas, landmarks, indices, w, h, color, thickness, closed=False):
    """在画布上绘制关键点连线"""
    pts = np.array([landmark_to_pixel(landmarks[i], w, h) for i in indices], np.int32)
    if closed:
        cv2.polylines(canvas, [pts], isClosed=True, color=color,
                       thickness=thickness, lineType=cv2.LINE_AA)
    else:
        cv2.polylines(canvas, [pts], isClosed=False, color=color,
                       thickness=thickness, lineType=cv2.LINE_AA)
