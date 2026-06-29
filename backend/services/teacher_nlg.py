"""
教师自然语言生成器 (Teacher NLG)
基于模板将结构化分析数据转化为画室老师风格的口语点评。

遵循 drawing.md 第六章:
  - 6.1 AI 教师系统角色
  - 6.6 错误与边界情况
  - 6.7 输出格式约束（结构化输出）

V1 (MVP) 不接入 LLM，使用规则模板实现同等效果。
"""
import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import Optional


# ============================================================
# 6.7 结构化输出 Schema 类型定义
# ============================================================

@dataclass
class Finding:
    severity: str        # "critical" | "suggestion"
    region: str          # "左眼" | "右眼" | "鼻子" | "嘴" | "整体" | ...
    content: str         # 具体点评 ≤50字
    action: str          # 修正建议 ≤20字

@dataclass
class AnalysisResult:
    summary: str                          # 一句话总结 ≤30字
    findings: list[Finding] = field(default_factory=list)
    next_step: str = ""                   # 下一步建议，可为空
    edge_case_warning: Optional[str] = None  # 边界情况提示


# ============================================================
# 6.6 边界情况检测
# ============================================================

def detect_edge_cases(image_bgr: np.ndarray) -> list[str]:
    """
    检测输入图像的质量问题。
    返回警告消息列表（空列表 = 无问题）。
    """
    warnings = []
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    # 1. 模糊检测 —— Laplacian 方差
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < 50:
        warnings.append(
            "这张照片不太清晰，五官的参考线可能不够准，你参考时自己再判断一下。"
        )
    elif laplacian_var < 100:
        warnings.append(
            "照片稍微有点模糊，五官边缘不够锐利，不过基本参考还是能用的。"
        )

    # 2. 过暗 / 过曝检测
    mean_val = gray.mean()
    if mean_val < 50:
        warnings.append(
            "照片光线比较暗，明暗参考不一定准确，三色阶图仅供参考大关系。"
        )
    elif mean_val > 210:
        warnings.append(
            "照片严重过曝，面部细节有丢失。明暗参考不一定准确，以你肉眼观察为准。"
        )

    # 3. 逆光检测 —— 背景很亮但前景很暗
    # 简单启发式：边缘区域比中心亮很多
    border_mean = np.concatenate([
        gray[0:10, :].flatten(),
        gray[-10:, :].flatten(),
        gray[:, 0:10].flatten(),
        gray[:, -10:].flatten(),
    ]).mean()
    center = gray[h//4:3*h//4, w//4:3*w//4]
    center_mean = center.mean()
    if border_mean > center_mean + 60:
        warnings.append(
            "照片光线比较极端，可能是逆光拍的。明暗参考不一定准确，细节以你肉眼观察为准。"
        )

    # 4. 画面几乎空白（素描初学者）
    std_val = gray.std()
    if std_val < 15:
        warnings.append(
            "这张画面几乎是空白的。刚开始画的话，先把大轮廓定出来。画完外轮廓和三庭再上传来看看。"
        )

    # 5. 对比度过低（可能是拍到了屏幕/实物，不是手绘）
    if std_val < 8 and mean_val > 100:
        warnings.append(
            "这张看起来不太像绘画作品。请上传你的素描，放在平光下正面拍摄。"
        )

    # 6. 图像太小
    if w < 200 or h < 200:
        warnings.append(
            "照片分辨率偏低，五官细节不够清晰。建议用清晰一点的照片。"
        )

    return warnings


def detect_face_edge_cases(landmarks, img_w: int, img_h: int) -> list[str]:
    """
    基于人脸关键点检测额外的边界情况。
    """
    warnings = []

    # 侧脸检测：比较左右脸的宽度
    # 用外眼角到脸颊边缘的距离来判断是否侧转
    left_eye_x = landmarks[42][0]  # 左眼外角
    right_eye_x = landmarks[39][0]  # 右眼外角
    nose_x = landmarks[30][0]  # 鼻尖

    left_face_edge = min(landmarks[i][0] for i in range(0, 17))
    right_face_edge = max(landmarks[i][0] for i in range(0, 17))

    left_dist = nose_x - left_face_edge
    right_dist = right_face_edge - nose_x

    if left_dist > 0 and right_dist > 0:
        asymmetry = abs(left_dist - right_dist) / max(left_dist, right_dist)
        if asymmetry > 0.35:
            warnings.append(
                "这张照片侧转角度比较大，五眼比例不适用，只看三庭和轮廓。"
            )

    return warnings


# ============================================================
# 6.4.1 比例分析 → 教师点评
# ============================================================

# 三庭各区域的绘画语言表述
_DIVISION_LABELS = {
    "上庭（发际线→眉线）": ("上庭", "额头"),
    "中庭（眉线→鼻底）": ("中庭", "眉线到鼻底"),
    "下庭（鼻底→下巴）": ("下庭", "鼻底到下巴"),
}

_FEATURE_ACTIONS = {
    "左眼": "往上提一点，对齐右眼",
    "右眼": "往上提一点，对齐左眼",
    "鼻底": "重新确认一下鼻底位置",
    "嘴角": "调整嘴角，对齐瞳孔方向",
    "下巴": "重新定一下下巴的位置",
    "两眼间距": "调整一下眼间距",
}


def _proportion_summary(findings_raw: list[dict]) -> str:
    """根据偏差列表生成一句话总体判断"""
    if not findings_raw:
        return "比例没有明显问题，结构基本到位。"

    criticals = [f for f in findings_raw if f["severity"] == "critical"]
    suggestions = [f for f in findings_raw if f["severity"] == "suggestion"]

    parts = []
    if criticals:
        worst = criticals[0]
        parts.append(f"{worst['region']}偏差最大")

    # 判断主要问题在三庭还是五眼
    has_santing = any(
        "庭" in f["region"] for f in findings_raw
    )
    has_wuyan = any(
        "眼" in f["region"] for f in findings_raw
    )

    if has_santing and has_wuyan:
        parts.append("三庭和五眼都需要调整")
    elif has_santing:
        parts.append("主要是三庭比例需要调整")
    elif has_wuyan:
        parts.append("主要是眼睛位置需要调整")
    else:
        parts.append("五官位置有些偏移")

    return "，".join(parts) + "。" if parts else "比例大致可以，细节上还有些小偏差。"


def _proportion_content(f: dict) -> str:
    """根据测量数据生成一条画室老师风格的点评"""
    region = f["region"]
    direction = f.get("direction", "")
    deviation = f.get("deviation", 0)

    # 三庭点评模板
    if "上庭" in region:
        if "长" in direction:
            return "发际线到眉线的距离偏长，额头画大了。注意发际线往下收一点。"
        else:
            return "发际线到眉线的距离偏短，额头画窄了。眉线往上移一点。"

    if "中庭" in region:
        if "长" in direction:
            return "眉线到鼻底的距离偏长，中庭拉得太开了。把鼻底往上提一提。"
        else:
            return "眉线到鼻底的距离偏短，中庭收得太紧。鼻底往下放一点。"

    if "下庭" in region:
        if "长" in direction:
            return "鼻底到下巴的距离偏长，下巴画得太低了。把下巴往上收一收。"
        else:
            return "鼻底到下巴的距离偏短，下巴收得太高了。下巴往下放一点。"

    # 五眼点评
    if "眼间距" in region:
        if "窄" in direction:
            return "两眼间距偏窄，小于一只眼宽。两只眼睛往左右各分一点。"
        else:
            return "两眼间距偏宽，大于一只眼宽。两只眼睛往中间各收一点。"

    # 五官偏移
    for feature in ["左眼", "右眼", "鼻底", "嘴角", "下巴"]:
        if feature in region:
            if "偏高" in direction:
                return f"{feature}位置偏高了。往下移一点，和其他五官对齐。"
            elif "偏低" in direction:
                return f"{feature}位置偏低了。往上移一点，和其他五官对齐。"
            elif "偏左" in direction:
                return f"{feature}位置偏左了。往右移一点，回到中轴线附近。"
            elif "偏右" in direction:
                return f"{feature}位置偏右了。往左移一点，回到中轴线附近。"
            elif "偏移" in direction:
                return f"{feature}位置有偏差，整体调整一下和参考图对齐。"
            return f"{feature}位置需要调整。"

    return f"{region}：{direction}。"


def _proportion_action(region: str, direction: str) -> str:
    """生成修正建议"""
    return _FEATURE_ACTIONS.get(region, "对着参考图重新确认一下位置")


def generate_proportion_feedback(raw_analysis: dict) -> AnalysisResult:
    """
    将比例分析原始数据转化为教师风格点评。

    输入格式: proportion_analysis.analyze_proportion() 的返回值
    输出格式: AnalysisResult (符合 6.7 schema)
    """
    if not raw_analysis.get("success"):
        return AnalysisResult(
            summary=raw_analysis.get("message", "分析失败"),
            findings=[],
        )

    raw_findings = raw_analysis.get("findings", [])

    # 生成自然语言 findings
    nl_findings = []
    for f in raw_findings:
        content = _proportion_content(f)
        action = _proportion_action(f["region"], f.get("direction", ""))
        # 截断超长内容
        if len(content) > 50:
            content = content[:48] + "…"
        if len(action) > 20:
            action = action[:18] + "…"

        nl_findings.append(Finding(
            severity=f.get("severity", "suggestion"),
            region=f.get("region", "整体"),
            content=content,
            action=action,
        ))

    # 限制最多3条
    nl_findings = nl_findings[:3]

    # 生成总结
    summary = _proportion_summary(raw_findings)

    return AnalysisResult(
        summary=summary,
        findings=nl_findings,
        next_step="先修正比例问题，再进入明暗阶段。",
    )


# ============================================================
# 6.4.2 黑白灰分析 → 教师点评
# ============================================================

def _value_summary(findings: list[dict]) -> str:
    """生成黑白灰总体判断"""
    if not findings:
        return "黑白灰大关系基本对的。"

    criticals = [f for f in findings if f["severity"] == "critical"]
    parts = []

    if criticals:
        worst = criticals[0]
        if "暗部" in worst.get("region", ""):
            parts.append("暗部需要调整")
        elif "灰面" in worst.get("region", ""):
            parts.append("灰面比例不太对")
        elif "亮部" in worst.get("region", ""):
            parts.append("高光区域需要修正")
        elif "整体" in worst.get("region", ""):
            parts.append("整体对比度需要调整")

    dark_ok = not any("暗部" in f.get("region", "") and f["severity"] == "critical"
                      for f in findings)
    light_ok = not any("亮部" in f.get("region", "") and f["severity"] == "critical"
                      for f in findings)

    if dark_ok and light_ok and not parts:
        parts.append("大关系基本到位，暗部和亮部分布合理")

    return "，".join(parts) + ("。" if parts else "黑白灰关系基本准确，大关系到位。")


def _value_content(f: dict) -> str:
    """根据黑白灰分析数据生成点评"""
    region = f.get("region", "")
    msg = f.get("message", "")

    # 提取核心信息，去除原始百分比数据
    if "暗部不足" in msg:
        return "暗部面积不够，暗面压得不够深。大胆加重暗部，先把暗面统一起来。"
    if "暗部过重" in msg:
        return "暗部面积偏大，画面太黑了。亮面和灰面的空间被压缩了。"
    if "灰面不足" in msg:
        return "灰面太少，暗部到亮部之间过渡不够。中间调可以再丰富一些。"
    if "灰面过重" in msg:
        return "灰面面积偏大，导致画面发灰、黑白拉不开。压暗暗部、提亮高光。"
    if "高光不足" in msg:
        return "亮部留白不够，高光区域被涂灰了。用橡皮把高光位置提一下。"
    if "高光过大" in msg:
        return "亮部面积偏大，高光留白太多。亮面收一收，给灰面多留点空间。"
    if "对比度不足" in msg:
        return "整体对比度不够，画面偏灰。加深暗部的同时提亮高光，把大关系拉开。"
    if "对比度过强" in msg:
        return "整体对比度过强，中间调缺失。增加灰面过渡，让转折柔和一些。"
    if "基本准确" in msg:
        return "黑白灰分布和参考图基本一致，大关系对。"
    if "暗部" in region:
        return "暗部区域和参考图有偏差，重新确认暗面的位置和深度。"
    if "灰面" in region:
        return "灰面区域和参考图有偏差，调整中间调的分布。"
    if "亮部" in region:
        return "亮部区域和参考图有偏差，重新确认高光的位置。"
    return msg[:50]


def _value_action(region: str) -> str:
    actions = {
        "暗部": "大胆加重暗面，先统一",
        "灰面": "调整中间调分布",
        "亮部/高光": "用橡皮提一下高光",
        "整体": "先拉开大关系",
    }
    return actions.get(region, "参考三色阶图调整")


def generate_value_feedback(raw_analysis: dict) -> AnalysisResult:
    """
    将黑白灰分析原始数据转化为教师风格点评。
    """
    if not raw_analysis.get("success"):
        return AnalysisResult(
            summary="明暗分析失败，请重新上传。",
            findings=[],
        )

    raw_findings = raw_analysis.get("findings", [])

    nl_findings = []
    for f in raw_findings:
        content = _value_content(f)
        action = _value_action(f.get("region", ""))
        if len(content) > 50:
            content = content[:48] + "…"
        if len(action) > 20:
            action = action[:18] + "…"

        nl_findings.append(Finding(
            severity=f.get("severity", "suggestion"),
            region=f.get("region", "整体"),
            content=content,
            action=action,
        ))

    nl_findings = nl_findings[:3]
    summary = _value_summary(raw_findings)

    return AnalysisResult(
        summary=summary,
        findings=nl_findings,
        next_step="黑白灰大关系调好后，再处理过渡和细节。",
    )


# ============================================================
# 6.2 比例图文字讲解（V2，但 MVP 预留接口）
# ============================================================

def generate_proportion_description(measurements: dict) -> AnalysisResult:
    """
    根据三庭五眼测量数据，生成比例图讲解文字。

    输入格式: proportion_analysis._extract_measurements() 的返回值
    """
    findings = []
    upper = measurements.get("upper_ratio", 0.33)
    middle = measurements.get("middle_ratio", 0.33)
    lower = measurements.get("lower_ratio", 0.33)
    eye_gap = measurements.get("eye_gap_ratio", 1.0)

    # 三庭分析
    ideal = 0.333
    deviations = []

    for name, val in [("上庭", upper), ("中庭", middle), ("下庭", lower)]:
        dev = val - ideal
        if abs(dev) > 0.03:
            direction = "略长" if dev > 0 else "略短"
            deviations.append(f"{name}{direction}")

    if len(deviations) <= 1:
        summary = "这张照片三庭比较标准"
    elif len(deviations) == 2:
        summary = f"三庭基本均衡，但{'、'.join(deviations)}"
    else:
        summary = f"三庭都有偏——{'、'.join(deviations)}"

    # 五眼分析
    if abs(eye_gap - 1.0) < 0.05:
        summary += "，五眼比例也基本对称。"
    elif eye_gap < 1.0:
        summary += "。两眼间距偏窄，小于一只眼宽。"
        findings.append(Finding(
            severity="suggestion",
            region="两眼间距",
            content="两眼间距偏窄，小于一只眼宽。画的时候注意往左右各分一点。",
            action="眼距放宽一点",
        ))
    else:
        summary += "。两眼间距偏宽。"
        findings.append(Finding(
            severity="suggestion",
            region="两眼间距",
            content="两眼间距偏宽，大于一只眼宽。画的时候往中间收一收。",
            action="眼距收窄一点",
        ))

    # 三庭偏差详情
    for name, val in [("上庭", upper), ("中庭", middle), ("下庭", lower)]:
        dev = val - ideal
        if abs(dev) > 0.03:
            direction = "长" if dev > 0 else "短"
            if name == "上庭":
                detail = f"发际线到眉线的距离偏{direction}"
            elif name == "中庭":
                detail = f"眉线到鼻底的距离偏{direction}"
            else:
                detail = f"鼻底到下巴的距离偏{direction}"
            findings.append(Finding(
                severity="suggestion" if abs(dev) < 0.06 else "critical",
                region=f"{name}（发际线→眉线）" if name == "上庭" else
                       f"{name}（眉线→鼻底）" if name == "中庭" else
                       f"{name}（鼻底→下巴）",
                content=f"{detail}，画的时候注意调整。",
                action="对着比例图确认位置",
            ))

    return AnalysisResult(
        summary=summary[:30],
        findings=findings[:3],
        next_step="",
    )


# ============================================================
# 工具函数：生成 API 响应格式
# ============================================================

def make_api_response(result: AnalysisResult, edge_warnings: list[str] = None,
                      extra_data: dict = None) -> dict:
    """
    将 AnalysisResult 组装为符合 6.7 schema 的 API 响应。
    """
    response = {
        "summary": result.summary,
        "findings": [
            {
                "severity": f.severity,
                "region": f.region,
                "content": f.content,
                "action": f.action,
            }
            for f in result.findings
        ],
        "next_step": result.next_step,
    }

    if edge_warnings:
        response["edge_case_warnings"] = edge_warnings

    if extra_data:
        response.update(extra_data)

    return response
