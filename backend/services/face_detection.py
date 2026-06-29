"""
dlib 68 点人脸关键点检测封装。
替代 MediaPipe（因 WSL 无 libGLESv2），提供 68 点人脸关键点。

dlib 68 点分布:
  0-16:  下颌轮廓 (17点)
  17-21: 右眉 (5点)
  22-26: 左眉 (5点)
  27-35: 鼻子 (9点: 27-30鼻梁, 31-35鼻底)
  36-41: 右眼 (6点)
  42-47: 左眼 (6点)
  48-67: 嘴 (20点: 48-59外轮廓, 60-67内轮廓)
"""
import os
import dlib
import numpy as np
import cv2

# 模型路径
_MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
_MODEL_PATH = os.path.join(os.path.dirname(_MODEL_DIR), "shape_predictor_68_face_landmarks.dat")

# 全局单例
_face_detector = None
_shape_predictor = None


def _get_detector():
    """懒加载 dlib 检测器"""
    global _face_detector, _shape_predictor
    if _face_detector is None:
        _face_detector = dlib.get_frontal_face_detector()
    if _shape_predictor is None:
        if not os.path.exists(_MODEL_PATH):
            raise FileNotFoundError(
                f"dlib 模型文件未找到: {_MODEL_PATH}\n"
                f"请下载到: {_MODEL_PATH}"
            )
        _shape_predictor = dlib.shape_predictor(_MODEL_PATH)
    return _face_detector, _shape_predictor


def get_face_landmarks(image_bgr: np.ndarray):
    """
    检测人脸 68 关键点。

    Args:
        image_bgr: BGR 格式的 numpy 图像

    Returns:
        (landmarks_list, image_rgb, full_shape)
        landmarks_list: 68 个 (x, y) 坐标的列表
        image_rgb: RGB 格式图像
        full_shape: dlib full_object_detection 对象

        如果未检测到人脸，返回 (None, image_rgb, None)
    """
    detector, predictor = _get_detector()
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    faces = detector(gray, 1)
    if len(faces) == 0:
        return None, image_rgb, None

    # 取最大的人脸
    face = max(faces, key=lambda r: r.width() * r.height())
    shape = predictor(gray, face)

    # 转为 (x, y) 列表
    landmarks = [(shape.part(i).x, shape.part(i).y) for i in range(68)]

    return landmarks, image_rgb, shape


def landmark_to_pixel(landmark, img_w, img_h):
    """
    dlib 的点已经是像素坐标，此函数保持 API 兼容。
    landmark 可以是 (x, y) 元组或 dlib point 对象。
    """
    if isinstance(landmark, tuple):
        return int(landmark[0]), int(landmark[1])
    return int(landmark.x), int(landmark.y)


# ---- dlib 68 点关键点索引常量 ----
# 参考: https://ibug.doc.ic.ac.uk/resources/facial-point-annotations/

# 下颌轮廓（用于面部外轮廓）
FACE_OVAL = list(range(0, 17))  # 0-16

# 眼睛（dlib 将左右眼定义为从观察者视角）
# 左眼（图中右侧）: 42-47 → 42=外角, 45=内角
# 右眼（图中左侧）: 36-41 → 36=内角, 39=外角
LEFT_EYE = list(range(42, 48))   # 42-47
RIGHT_EYE = list(range(36, 42))  # 36-41

# 眉毛
LEFT_EYEBROW = list(range(22, 27))   # 22-26
RIGHT_EYEBROW = list(range(17, 22))  # 17-21

# 鼻子
NOSE_BRIDGE = [27, 28, 29, 30]      # 鼻梁
NOSE_BOTTOM = [31, 32, 33, 34, 35]  # 鼻底

# 嘴唇
LIPS_OUTER = list(range(48, 60))    # 外轮廓 48-59
LIPS_INNER = list(range(60, 68))    # 内轮廓 60-67

# ---- 三庭五眼关键点 ----
# 发际线: dlib 没有发际线点，用 face bounding box 顶部估算
# 眉线
LEFT_EYEBROW_MID = 24   # 左眉中点
RIGHT_EYEBROW_MID = 19  # 右眉中点
GLABELLA = 27           # 眉间（鼻梁起点）

# 眼线
LEFT_EYE_CENTER_TOP = 43  # 左眼上缘中点
RIGHT_EYE_CENTER_TOP = 38  # 右眼上缘中点
LEFT_EYE_OUTER = 42       # 左眼外角
LEFT_EYE_INNER = 45       # 左眼内角
RIGHT_EYE_INNER = 36      # 右眼内角（注意dlib视角：36是靠近鼻子的）
RIGHT_EYE_OUTER = 39      # 右眼外角

# 鼻底
NOSE_TIP = 30
NOSE_BOTTOM_CENTER = 33

# 下巴
CHIN = 8
CHIN_LEFT = 5
CHIN_RIGHT = 11

# 嘴
MOUTH_LEFT = 48
MOUTH_RIGHT = 54
MOUTH_TOP = 51
MOUTH_BOTTOM = 57

# 面部宽度参考点
FACE_LEFT = 1   # 左脸颊
FACE_RIGHT = 15  # 右脸颊

# 发际线估算点（用bounding box顶部代替）
# 这个在比例图生成时通过 face.top() 获取
