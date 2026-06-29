"""
AI Drawing Tutor — MVP 后端 API
FastAPI 应用，提供参考图生成和作品分析两大功能。
遵循 drawing.md 第六章 Prompt 设计规范:
  - 6.1 AI 教师系统角色（模板化 NLG）
  - 6.6 错误与边界情况
  - 6.7 输出格式约束（结构化输出）
"""
import os
import uuid
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from services.proportion import generate_proportion_diagram
from services.line_art import generate_line_art
from services.three_tone import generate_three_tone
from services.grayscale_sketch import generate_grayscale_sketch
from services.image_correction import correct_perspective
from services.proportion_analysis import analyze_proportion
from services.value_analysis import analyze_value
from services.teacher_nlg import (
    detect_edge_cases,
    detect_face_edge_cases,
    generate_proportion_feedback,
    generate_value_feedback,
    generate_proportion_description,
    make_api_response,
)

app = FastAPI(title="AI Drawing Tutor MVP", version="0.2.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 上传和输出目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(os.path.dirname(BASE_DIR), "uploads")
OUTPUT_DIR = os.path.join(os.path.dirname(BASE_DIR), "outputs")
FRONTEND_DIR = os.path.join(os.path.dirname(BASE_DIR), "frontend")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FRONTEND_DIR, exist_ok=True)


def _read_image(file_data: bytes) -> np.ndarray:
    """从上传的字节数据读取为 OpenCV BGR 图像"""
    nparr = np.frombuffer(file_data, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


def _save_output(img: np.ndarray, prefix: str) -> str:
    """保存输出图片并返回文件名"""
    filename = f"{prefix}_{uuid.uuid4().hex[:8]}.jpg"
    filepath = os.path.join(OUTPUT_DIR, filename)
    cv2.imwrite(filepath, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return filename


# ============================================================
#  功能1：参考图生成 API（4 个端点 + 一键生成）
# ============================================================

@app.post("/api/generate/proportion")
async def api_proportion(file: UploadFile = File(...)):
    """
    生成比例图 —— 在原图上标注三庭五眼辅助线。
    附带边界情况检测和比例文字讲解（6.2 + 6.6）。
    """
    img = _read_image(await file.read())
    if img is None:
        return JSONResponse({"error": "无法读取图片，请确认上传的是有效图片文件"}, status_code=400)

    # 边界检测
    edge_warnings = detect_edge_cases(img)

    result = generate_proportion_diagram(img)
    if result is None:
        edge_warnings.insert(0, "这张照片没检测到人脸，换一张正面清晰的照片试试。")
        return JSONResponse({
            "error": "未检测到人脸",
            "edge_case_warnings": edge_warnings,
        }, status_code=422)

    filename = _save_output(result, "proportion")
    response = {
        "filename": filename,
        "url": f"/outputs/{filename}",
    }

    if edge_warnings:
        response["edge_case_warnings"] = edge_warnings

    return response


@app.post("/api/generate/line-art")
async def api_line_art(file: UploadFile = File(...)):
    """生成线稿图 —— 提取轮廓，适合临摹。"""
    img = _read_image(await file.read())
    if img is None:
        return JSONResponse({"error": "无法读取图片"}, status_code=400)

    edge_warnings = detect_edge_cases(img)
    result = generate_line_art(img)
    filename = _save_output(result, "lineart")

    response = {"filename": filename, "url": f"/outputs/{filename}"}
    if edge_warnings:
        response["edge_case_warnings"] = edge_warnings
    return response


@app.post("/api/generate/three-tone")
async def api_three_tone(file: UploadFile = File(...)):
    """生成三色阶图 —— 归纳为黑/灰/白三个明暗层次。"""
    img = _read_image(await file.read())
    if img is None:
        return JSONResponse({"error": "无法读取图片"}, status_code=400)

    edge_warnings = detect_edge_cases(img)
    result = generate_three_tone(img, return_mask=False)
    if isinstance(result, tuple):
        result = result[0]
    filename = _save_output(result, "threetone")

    response = {"filename": filename, "url": f"/outputs/{filename}"}
    if edge_warnings:
        response["edge_case_warnings"] = edge_warnings
    return response


@app.post("/api/generate/grayscale-sketch")
async def api_grayscale_sketch(file: UploadFile = File(...)):
    """生成灰度素描图 —— 高对比灰度参考。"""
    img = _read_image(await file.read())
    if img is None:
        return JSONResponse({"error": "无法读取图片"}, status_code=400)

    edge_warnings = detect_edge_cases(img)
    result = generate_grayscale_sketch(img)
    filename = _save_output(result, "sketch")

    response = {"filename": filename, "url": f"/outputs/{filename}"}
    if edge_warnings:
        response["edge_case_warnings"] = edge_warnings
    return response


@app.post("/api/generate/all")
async def api_generate_all(file: UploadFile = File(...)):
    """一键生成全部 4 种参考图 + 边界情况检测。"""
    img = _read_image(await file.read())
    if img is None:
        return JSONResponse({"error": "无法读取图片"}, status_code=400)

    edge_warnings = detect_edge_cases(img)
    results = {"images": {}, "edge_case_warnings": edge_warnings}

    # 比例图
    prop = generate_proportion_diagram(img)
    if prop is not None:
        fname = _save_output(prop, "proportion")
        results["images"]["proportion"] = {"filename": fname, "url": f"/outputs/{fname}"}
    else:
        results["images"]["proportion"] = None
        results["edge_case_warnings"].insert(
            0, "这张照片没检测到人脸，换一张正面清晰的照片试试。"
        )

    # 线稿图
    line = generate_line_art(img)
    fname = _save_output(line, "lineart")
    results["images"]["line_art"] = {"filename": fname, "url": f"/outputs/{fname}"}

    # 三色阶图
    tone = generate_three_tone(img, return_mask=False)
    if isinstance(tone, tuple):
        tone = tone[0]
    fname = _save_output(tone, "threetone")
    results["images"]["three_tone"] = {"filename": fname, "url": f"/outputs/{fname}"}

    # 灰度素描图
    sketch = generate_grayscale_sketch(img)
    fname = _save_output(sketch, "sketch")
    results["images"]["grayscale_sketch"] = {"filename": fname, "url": f"/outputs/{fname}"}

    return results


# ============================================================
#  功能2：作品分析 API（3 个端点 + 教师风格反馈）
# ============================================================

@app.post("/api/analyze/correct")
async def api_correct(file: UploadFile = File(...)):
    """图像校正 —— 检测纸张边界 + 透视矫正 + 裁切。"""
    img = _read_image(await file.read())
    if img is None:
        return JSONResponse({"error": "无法读取图片"}, status_code=400)

    edge_warnings = detect_edge_cases(img)
    result = correct_perspective(img)

    response = {}
    if result is None:
        filename = _save_output(img, "original")
        response = {
            "corrected": False,
            "message": "未检测到纸张边界，返回原图",
            "filename": filename,
            "url": f"/outputs/{filename}",
        }
    else:
        filename = _save_output(result, "corrected")
        response = {
            "corrected": True,
            "filename": filename,
            "url": f"/outputs/{filename}",
        }

    if edge_warnings:
        response["edge_case_warnings"] = edge_warnings
    return response


@app.post("/api/analyze/proportion")
async def api_analyze_proportion(
    reference: UploadFile = File(...),
    artwork: UploadFile = File(...),
):
    """
    比例分析（6.4.1）—— 以画室老师风格给出反馈。

    对比参考照片和用户作品的面部比例，
    输出符合 6.7 结构化 schema 的教师点评。
    """
    ref_img = _read_image(await reference.read())
    art_img = _read_image(await artwork.read())

    if ref_img is None or art_img is None:
        return JSONResponse({"error": "无法读取图片"}, status_code=400)

    # 边界检测（去重）
    raw_warnings = detect_edge_cases(ref_img) + detect_edge_cases(art_img)
    edge_warnings = list(dict.fromkeys(raw_warnings))  # 去重保序

    # 图像校正
    corrected = correct_perspective(art_img)
    if corrected is not None:
        art_img = corrected

    # 原始分析数据
    raw_result = analyze_proportion(ref_img, art_img)

    # 转化为教师风格点评（6.4.1）
    feedback = generate_proportion_feedback(raw_result)

    # 组装符合 6.7 schema 的响应
    extra = {
        "raw_measurements": {
            "reference": raw_result.get("reference_measurements"),
            "artwork": raw_result.get("artwork_measurements"),
        } if raw_result.get("success") else None,
    }
    return make_api_response(feedback, edge_warnings=edge_warnings, extra_data=extra)


@app.post("/api/analyze/value")
async def api_analyze_value(
    reference: UploadFile = File(...),
    artwork: UploadFile = File(...),
):
    """
    黑白灰分析（6.4.2）—— 以画室老师风格给出反馈。

    对比参考图和用户作品的三色阶分布，
    输出符合 6.7 结构化 schema 的教师点评。
    """
    ref_img = _read_image(await reference.read())
    art_img = _read_image(await artwork.read())

    if ref_img is None or art_img is None:
        return JSONResponse({"error": "无法读取图片"}, status_code=400)

    # 边界检测（去重）
    raw_warnings = detect_edge_cases(ref_img) + detect_edge_cases(art_img)
    edge_warnings = list(dict.fromkeys(raw_warnings))  # 去重保序

    # 图像校正
    corrected = correct_perspective(art_img)
    if corrected is not None:
        art_img = corrected

    # 原始分析
    raw_result = analyze_value(ref_img, art_img)

    # 教师点评（6.4.2）
    feedback = generate_value_feedback(raw_result)

    # 6.7 schema
    extra = {
        "raw_distribution": {
            "reference": raw_result.get("reference_distribution"),
            "artwork": raw_result.get("artwork_distribution"),
        },
        "contrast_ratio": raw_result.get("contrast_ratio"),
    }
    return make_api_response(feedback, edge_warnings=edge_warnings, extra_data=extra)


# ============================================================
#  健康检查
# ============================================================

@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "version": "0.2.0",
        "features": {
            "generate": ["proportion", "line-art", "three-tone", "grayscale-sketch"],
            "analyze": ["correct", "proportion", "value"],
        },
        "prompt_version": "V1 (MVP) — 6.1 + 6.6 + 6.7",
    }


# ============================================================
#  文件管理 API
# ============================================================

@app.get("/api/files")
async def list_files(dir: str = "uploads"):
    """列出 uploads 或 outputs 目录中的文件"""
    target = UPLOAD_DIR if dir == "uploads" else OUTPUT_DIR
    if not os.path.exists(target):
        return []
    files = []
    for f in sorted(os.listdir(target), reverse=True):
        path = os.path.join(target, f)
        if os.path.isfile(path) and f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp')):
            stat = os.stat(path)
            files.append({
                "name": f,
                "size": stat.st_size,
                "modified": stat.st_mtime,
                "url": f"/api/uploads/{f}" if dir == "uploads" else f"/outputs/{f}",
            })
    return files


@app.post("/api/files/upload")
async def upload_file(file: UploadFile = File(...)):
    """上传文件到 uploads 目录"""
    if not file.filename.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp')):
        return JSONResponse({"error": "仅支持 JPG/PNG/WEBP/BMP 格式"}, status_code=400)
    filename = f"{uuid.uuid4().hex[:8]}_{file.filename}"
    filepath = os.path.join(UPLOAD_DIR, filename)
    with open(filepath, "wb") as f:
        f.write(await file.read())
    return {"filename": filename, "url": f"/api/uploads/{filename}"}


@app.get("/api/uploads/{filename}")
async def serve_upload(filename: str):
    """提供上传的原始文件"""
    filepath = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(filepath):
        return JSONResponse({"error": "文件不存在"}, status_code=404)
    return FileResponse(filepath)


# ============================================================
#  静态文件
# ============================================================

@app.get("/outputs/{filename}")
async def serve_output(filename: str):
    """提供生成的图片文件"""
    filepath = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(filepath):
        return JSONResponse({"error": "文件不存在"}, status_code=404)
    return FileResponse(filepath, media_type="image/jpeg")


@app.get("/")
async def serve_frontend():
    """前端首页"""
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


# ============================================================
#  启动
# ============================================================

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8765)
