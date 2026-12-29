# -*- coding: utf-8 -*-
"""全局配置：路径、默认模型版本、Label Studio 连接"""
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 模型目录与注册表（模型版本 -> 文件/数据集版本/指标）
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_REGISTRY = os.path.join(MODEL_DIR, "registry.json")

# 数据存储（模板、成绩记录、反馈队列、数据集快照）
DATA_DIR = os.path.join(BASE_DIR, "data")
TEMPLATE_DIR = os.path.join(DATA_DIR, "templates")
RECORD_DIR = os.path.join(DATA_DIR, "records")
FEEDBACK_DIR = os.path.join(DATA_DIR, "feedback")
SNAPSHOT_DIR = os.path.join(DATA_DIR, "snapshots")

# Label Studio（外部标注服务，只通过公开 API 交互）
LABEL_STUDIO_URL = os.environ.get("LABEL_STUDIO_URL", "")   # 如 http://localhost:8080
LABEL_STUDIO_TOKEN = os.environ.get("LABEL_STUDIO_TOKEN", "")
LABEL_STUDIO_PROJECT = int(os.environ.get("LABEL_STUDIO_PROJECT", "1"))

# 默认模型版本（与 models/registry.json 的 default 保持一致）
DEFAULT_MODEL_VERSION = "yolov8n-sheet-v5"

for d in (MODEL_DIR, DATA_DIR, TEMPLATE_DIR, RECORD_DIR, FEEDBACK_DIR, SNAPSHOT_DIR):
    os.makedirs(d, exist_ok=True)
