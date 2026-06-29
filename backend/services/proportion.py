"""
比例图生成 —— 在原始照片上标注三庭五眼等辅助线（基于 dlib 68 点）。
"""
import cv2
import numpy as np
from .face_detection import (
    get_face_landmarks,
    landmark_to_pixel,
    FACE_OVAL,
    LEFT_EYE, RIGHT_EYE,
    LEFT_EYEBROW, RIGHT_EYEBROW,
    LIPS_OUTER, NOSE_BOTTOM, NOSE_BRIDGE,
    LEFT_EYEBROW_MID, RIGHT_EYEBROW_MID,
    LEFT_EYE_CENTER_TOP, RIGHT_EYE_CENTER_TOP,
    LEFT_EYE_OUTER, LEFT_EYE_INNER,
    RIGHT_EYE_INNER, RIGHT_EYE_OUTER,
    NOSE_TIP, NOSE_BOTTOM_CENTER,
    CHIN, CHIN_LEFT, CHIN_RIGHT,
    MOUTH_TOP, MOUTH_BOTTOM,
    FACE_LEFT, FACE_RIGHT,
)


def generate_proportion_diagram(image_bgr: np.ndarray) -> np.ndarray | None:
    """
    在输入人像照片上绘制三庭五眼辅助线。

    Args:
        image_bgr: BGR 格式的输入图像

    Returns:
        带有辅助线标注的 BGR 图像，或 None（未检测到人脸时）
    """
    result = get_face_landmarks(image_bgr)
    if result is None or result[0] is None:
        return None

    landmarks, image_rgb, shape = result
    h, w = image_bgr.shape[:2]
    output = image_bgr.copy()

    # ---- 1. 绘制脸部轮廓 ----
    # 下颌轮廓
    _draw_polyline(output, landmarks, FACE_OVAL, w, h,
                   color=(0, 255, 0), thickness=2, closed=False)

    # ---- 2. 绘制五官轮廓 ----
    for indices, color in [
        (LEFT_EYE, (255, 200, 100)),
        (RIGHT_EYE, (255, 200, 100)),
        (LEFT_EYEBROW, (200, 150, 50)),
        (RIGHT_EYEBROW, (200, 150, 50)),
        (LIPS_OUTER, (100, 200, 255)),
    ]:
        _draw_polyline(output, landmarks, indices, w, h,
                       color=color, thickness=1, closed=True)

    # 鼻底用独立曲线
    _draw_polyline(output, landmarks, NOSE_BOTTOM, w, h,
                   color=(100, 255, 200), thickness=1, closed=False)

    # ---- 3. 三庭辅助线 ----
    # 发际线: dlib 没有发际线关键点，通过 face bounding box + 眉毛位置估算
    brow_y_pts = [landmark_to_pixel(landmarks[i], w, h)[1]
                  for i in [LEFT_EYEBROW_MID, RIGHT_EYEBROW_MID]]
    brow_y = int(np.mean(brow_y_pts))

    # 估算发际线: 眉毛上方约 1/3 面部高度
    chin_y = landmark_to_pixel(landmarks[CHIN], w, h)[1]
    face_height_estimate = chin_y - brow_y
    hairline_y = max(0, brow_y - face_height_estimate)

    # 鼻底线
    nose_y = landmark_to_pixel(landmarks[NOSE_BOTTOM_CENTER], w, h)[1]

    # 三庭水平线
    for y, label, color in [
        (hairline_y, "Hairline (est.)", (255, 255, 0)),
        (brow_y, "Brow line", (255, 255, 0)),
        (nose_y, "Nose bottom", (255, 255, 0)),
        (chin_y, "Chin", (255, 255, 0)),
    ]:
        cv2.line(output, (10, y), (w - 10, y), color, 2)
        cv2.putText(output, label, (20, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # 三庭比例标注
    upper = brow_y - hairline_y
    middle = nose_y - brow_y
    lower = chin_y - nose_y
    cv2.putText(output, f"Upper: {upper}px  Middle: {middle}px  Lower: {lower}px",
                (10, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

    # ---- 4. 中轴线 ----
    nose_x = landmark_to_pixel(landmarks[NOSE_TIP], w, h)[0]
    cv2.line(output, (nose_x, hairline_y),
             (nose_x, chin_y), (0, 255, 255), 2, cv2.LINE_AA)

    # ---- 5. 五眼辅助线 ----
    left_eye_outer = landmark_to_pixel(landmarks[LEFT_EYE_OUTER], w, h)
    left_eye_inner = landmark_to_pixel(landmarks[LEFT_EYE_INNER], w, h)
    right_eye_inner = landmark_to_pixel(landmarks[RIGHT_EYE_INNER], w, h)
    right_eye_outer = landmark_to_pixel(landmarks[RIGHT_EYE_OUTER], w, h)

    eye_width = left_eye_inner[0] - left_eye_outer[0]
    eye_gap = right_eye_inner[0] - left_eye_inner[0]

    # dlib 的左右眼定义是相反的（从观察者视角）
    # LEFT_EYE = 图中右侧的眼睛（人物左眼）
    # 我们需要矫正: 人物左眼的x坐标 < 人物右眼的x坐标
    # 如果检测到的 left_eye_outer > right_eye_outer，说明视角需要翻转
    if left_eye_outer[0] > right_eye_outer[0]:
        # 交换左右眼
        left_eye_outer, right_eye_outer = right_eye_outer, left_eye_outer
        left_eye_inner, right_eye_inner = right_eye_inner, left_eye_inner
        eye_width = left_eye_inner[0] - left_eye_outer[0]
        eye_gap = right_eye_inner[0] - left_eye_inner[0]

    if eye_width <= 0:
        eye_width = 1

    draw_top = hairline_y - 20
    draw_bottom = chin_y + 20

    five_eye_xs = [
        (left_eye_outer[0] - eye_width, "1/5"),
        (left_eye_outer[0], "2/5"),
        (left_eye_inner[0], "inner"),
        (right_eye_inner[0], "inner"),
        (right_eye_outer[0], "4/5"),
        (right_eye_outer[0] + eye_width, "5/5"),
    ]

    for x, label in five_eye_xs:
        if 0 < x < w:
            cv2.line(output, (x, draw_top), (x, draw_bottom),
                     (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(output, label, (x + 3, draw_top + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    cv2.putText(output, f"Eye W: {eye_width}px  Gap: {eye_gap}px (ratio: {eye_gap/eye_width:.2f})",
                (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # ---- 6. 眼线 & 嘴线 ----
    eye_y = int(np.mean([landmark_to_pixel(landmarks[i], w, h)[1]
                         for i in [LEFT_EYE_CENTER_TOP, RIGHT_EYE_CENTER_TOP]]))
    mouth_y = landmark_to_pixel(landmarks[MOUTH_TOP], w, h)[1]

    for y, label in [(eye_y, "Eye line"), (mouth_y, "Mouth line")]:
        cv2.line(output, (10, y), (w - 10, y), (0, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(output, label, (w - 120, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 200), 1)

    return output


def _draw_polyline(img, landmarks, indices, w, h, color, thickness, closed=False):
    """在图像上绘制关键点连线"""
    pts = np.array([landmark_to_pixel(landmarks[i], w, h) for i in indices], np.int32)
    if closed:
        cv2.polylines(img, [pts], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)
    else:
        cv2.polylines(img, [pts], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)
