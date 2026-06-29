"""
黑白灰分析 —— 对比「参考图三色阶」与「用户作品三色阶」。
输出明暗偏差结论，如"暗部不足""灰面过重""高光过大"。
"""
import numpy as np
import cv2
from .three_tone import generate_three_tone


def analyze_value(reference_bgr: np.ndarray, artwork_bgr: np.ndarray) -> dict:
    """
    对比参考图和用户作品的黑白灰分布。

    Args:
        reference_bgr: 参考照片
        artwork_bgr: 用户作品（已校正）

    Returns:
        分析结果 dict:
        - findings: list of {severity, region, message}
        - reference_distribution: {dark, mid, light} 百分比
        - artwork_distribution: {dark, mid, light} 百分比
    """
    # 1. 生成两张图的三色阶
    ref_three, ref_masks = generate_three_tone(reference_bgr, return_mask=True)
    art_three, art_masks = generate_three_tone(artwork_bgr, return_mask=True)

    # 2. 计算色阶分布
    ref_dist = _compute_distribution(ref_masks)
    art_dist = _compute_distribution(art_masks)

    # 3. 对比分析
    findings = []

    for key, label, ideal_range in [
        ("dark", "暗部", (0.15, 0.40)),
        ("mid", "灰面", (0.25, 0.50)),
        ("light", "亮部/高光", (0.15, 0.40)),
    ]:
        ref_pct = ref_dist[key]
        art_pct = art_dist[key]
        diff = art_pct - ref_pct

        if abs(diff) > 0.08:  # 超过 8% 偏差
            if key == "dark":
                if diff < 0:
                    msg = f"暗部不足（参考 {ref_pct:.0%}，作品 {art_pct:.0%}）—— 暗面可以再加重一些"
                    severity = "critical"
                else:
                    msg = f"暗部过重（参考 {ref_pct:.0%}，作品 {art_pct:.0%}）—— 暗面压得太多了"
                    severity = "suggestion"
            elif key == "mid":
                if diff < 0:
                    msg = f"灰面不足（参考 {ref_pct:.0%}，作品 {art_pct:.0%}）—— 中间调可以再丰富一些"
                    severity = "suggestion"
                else:
                    msg = f"灰面过重（参考 {ref_pct:.0%}，作品 {art_pct:.0%}）—— 中间调面积偏大，黑白对比不够"
                    severity = "critical"
            else:  # light
                if diff < 0:
                    msg = f"高光不足（参考 {ref_pct:.0%}，作品 {art_pct:.0%}）—— 亮部被涂灰了"
                    severity = "critical"
                else:
                    msg = f"高光过大（参考 {ref_pct:.0%}，作品 {art_pct:.0%}）—— 留白太多"
                    severity = "suggestion"

            findings.append({
                "severity": severity,
                "region": label,
                "deviation": round(abs(diff), 3),
                "reference_pct": round(ref_pct, 3),
                "artwork_pct": round(art_pct, 3),
                "message": msg,
            })

    # 4. 全局对比度检查
    ref_gray = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2GRAY)
    art_gray = cv2.cvtColor(artwork_bgr, cv2.COLOR_BGR2GRAY)

    ref_contrast = float(np.std(ref_gray))
    art_contrast = float(np.std(art_gray))
    contrast_ratio = art_contrast / max(ref_contrast, 0.1)

    if contrast_ratio < 0.6:
        findings.append({
            "severity": "critical",
            "region": "整体",
            "deviation": round(1 - contrast_ratio, 3),
            "message": "作品整体对比度不足，画面偏灰。建议加深暗部、提亮高光。",
        })
    elif contrast_ratio > 1.5:
        findings.append({
            "severity": "suggestion",
            "region": "整体",
            "deviation": round(contrast_ratio - 1, 3),
            "message": "作品对比度过强，中间调缺失。建议增加灰面过渡。",
        })

    # 排序
    findings.sort(key=lambda f: (0 if f["severity"] == "critical" else 1, -f.get("deviation", 0)))
    findings = findings[:4]

    if not findings:
        findings.append({
            "severity": "suggestion",
            "region": "整体",
            "deviation": 0,
            "message": "黑白灰关系基本准确，大关系到位。",
        })

    return {
        "success": True,
        "findings": findings,
        "reference_distribution": ref_dist,
        "artwork_distribution": art_dist,
        "contrast_ratio": round(contrast_ratio, 2),
    }


def _compute_distribution(masks: dict) -> dict:
    """计算三色阶的面积百分比分布"""
    total = masks["dark"].sum() + masks["mid"].sum() + masks["light"].sum()
    if total == 0:
        return {"dark": 0.0, "mid": 0.0, "light": 0.0}

    return {
        "dark": round(float(masks["dark"].sum() / total), 3),
        "mid": round(float(masks["mid"].sum() / total), 3),
        "light": round(float(masks["light"].sum() / total), 3),
    }
