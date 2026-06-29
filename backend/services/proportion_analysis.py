"""
比例分析 —— 对比「参考照片」与「用户作品」的面部比例（基于 dlib 68 点）。
"""
import numpy as np
from .face_detection import (
    get_face_landmarks, landmark_to_pixel,
    NOSE_BOTTOM_CENTER, CHIN, NOSE_TIP,
    LEFT_EYEBROW_MID, RIGHT_EYEBROW_MID,
    LEFT_EYE_OUTER, LEFT_EYE_INNER,
    RIGHT_EYE_INNER, RIGHT_EYE_OUTER,
    LEFT_EYE_CENTER_TOP, RIGHT_EYE_CENTER_TOP,
    MOUTH_TOP,
)


def analyze_proportion(reference_bgr: np.ndarray, artwork_bgr: np.ndarray) -> dict:
    """
    对比参考照片和用户作品的面部比例。

    Args:
        reference_bgr: 参考照片（原始人像）
        artwork_bgr: 用户作品（已校正）

    Returns:
        分析结果 dict
    """
    ref_result = get_face_landmarks(reference_bgr)
    art_result = get_face_landmarks(artwork_bgr)

    if ref_result is None or ref_result[0] is None:
        return {"success": False, "status": "reference_no_face",
                "findings": [], "message": "参考照片中未检测到人脸"}

    if art_result is None or art_result[0] is None:
        return {"success": False, "status": "artwork_no_face",
                "findings": [], "message": "作品中未检测到人脸。请确保光线均匀、正面拍摄。"}

    ref_lm = ref_result[0]
    art_lm = art_result[0]
    ref_h, ref_w = reference_bgr.shape[:2]
    art_h, art_w = artwork_bgr.shape[:2]

    ref_measurements = _extract_measurements(ref_lm, ref_w, ref_h)
    art_measurements = _extract_measurements(art_lm, art_w, art_h)

    findings = []

    # 三庭偏差
    for key, label in [
        ("upper_ratio", "上庭（发际线→眉线）"),
        ("middle_ratio", "中庭（眉线→鼻底）"),
        ("lower_ratio", "下庭（鼻底→下巴）"),
    ]:
        ref_val = ref_measurements[key]
        art_val = art_measurements[key]
        deviation = abs(art_val - ref_val)
        direction = "偏短" if art_val < ref_val else "偏长"
        if deviation > 0.05:
            severity = "critical" if deviation > 0.10 else "suggestion"
            findings.append({
                "severity": severity, "region": label,
                "deviation": round(deviation, 3), "direction": direction,
                "message": f"{label}: {direction}（偏差 {deviation:.0%}）",
            })

    # 两眼间距偏差
    ref_er = ref_measurements["eye_gap_ratio"]
    art_er = art_measurements["eye_gap_ratio"]
    eye_dev = abs(art_er - ref_er)
    if eye_dev > 0.05:
        direction = "偏宽" if art_er > ref_er else "偏窄"
        findings.append({
            "severity": "critical" if eye_dev > 0.10 else "suggestion",
            "region": "两眼间距", "deviation": round(eye_dev, 3),
            "direction": direction,
            "message": f"两眼间距{direction}（偏差 {eye_dev:.0%}）",
        })

    # 五官位置偏移
    for pt_idx, label in [
        (LEFT_EYE_CENTER_TOP, "左眼"),
        (RIGHT_EYE_CENTER_TOP, "右眼"),
        (NOSE_BOTTOM_CENTER, "鼻底"),
        (MOUTH_TOP, "嘴角"),
        (CHIN, "下巴"),
    ]:
        ref_pt = _normalized_pos(ref_lm, pt_idx, ref_w, ref_h)
        art_pt = _normalized_pos(art_lm, pt_idx, art_w, art_h)

        dist = np.sqrt((ref_pt[0] - art_pt[0])**2 + (ref_pt[1] - art_pt[1])**2)
        dx = art_pt[0] - ref_pt[0]
        dy = art_pt[1] - ref_pt[1]

        if dist > 0.03:
            h_dir = ""
            v_dir = ""
            if abs(dx) > 0.01:
                h_dir = "偏左" if dx < 0 else "偏右"
            if abs(dy) > 0.01:
                v_dir = "偏高" if dy < 0 else "偏低"
            direction = f"{v_dir}{h_dir}".strip() or "偏移"
            severity = "critical" if dist > 0.06 else "suggestion"
            findings.append({
                "severity": severity, "region": label,
                "deviation": round(dist, 3), "direction": direction,
                "message": f"{label}位置{direction}",
            })

    findings.sort(key=lambda f: (0 if f["severity"] == "critical" else 1, -f["deviation"]))
    findings = findings[:4]

    if not findings:
        findings.append({
            "severity": "suggestion", "region": "整体",
            "deviation": 0, "direction": "准确",
            "message": "比例没有明显问题，整体结构到位。",
        })

    return {
        "success": True, "status": "ok",
        "findings": findings,
        "reference_measurements": ref_measurements,
        "artwork_measurements": art_measurements,
    }


def _extract_measurements(landmarks, img_w, img_h) -> dict:
    """从 68 点提取三庭五眼测量数据"""
    brow_y_pts = [landmark_to_pixel(landmarks[i], img_w, img_h)[1]
                  for i in [LEFT_EYEBROW_MID, RIGHT_EYEBROW_MID]]
    brow_y = np.mean(brow_y_pts)
    nose_y = landmark_to_pixel(landmarks[NOSE_BOTTOM_CENTER], img_w, img_h)[1]
    chin_y = landmark_to_pixel(landmarks[CHIN], img_w, img_h)[1]

    # 估算发际线
    face_h_est = chin_y - brow_y
    hairline_y = max(0, brow_y - face_h_est)

    face_height = chin_y - hairline_y
    if face_height <= 0:
        face_height = 1

    upper_ratio = (brow_y - hairline_y) / face_height
    middle_ratio = (nose_y - brow_y) / face_height
    lower_ratio = (chin_y - nose_y) / face_height

    # 五眼
    left_outer = landmark_to_pixel(landmarks[LEFT_EYE_OUTER], img_w, img_h)
    left_inner = landmark_to_pixel(landmarks[LEFT_EYE_INNER], img_w, img_h)
    right_inner = landmark_to_pixel(landmarks[RIGHT_EYE_INNER], img_w, img_h)
    right_outer = landmark_to_pixel(landmarks[RIGHT_EYE_OUTER], img_w, img_h)

    # 确保左右不搞反
    xs = [left_outer[0], left_inner[0], right_inner[0], right_outer[0]]
    xs_sorted = sorted(xs)
    leftmost = xs_sorted[0]
    left_inner_sorted = xs_sorted[1]
    right_inner_sorted = xs_sorted[2]
    rightmost = xs_sorted[3]

    eye_width = max(left_inner_sorted - leftmost, 1)
    eye_gap = right_inner_sorted - left_inner_sorted
    eye_gap_ratio = eye_gap / eye_width

    return {
        "upper_ratio": round(upper_ratio, 3),
        "middle_ratio": round(middle_ratio, 3),
        "lower_ratio": round(lower_ratio, 3),
        "eye_gap_ratio": round(eye_gap_ratio, 3),
        "face_height": int(face_height),
    }


def _normalized_pos(landmarks, idx, img_w, img_h):
    """获取归一化坐标 (0~1)"""
    pt = landmark_to_pixel(landmarks[idx], img_w, img_h)
    return np.array([pt[0] / img_w, pt[1] / img_h])
