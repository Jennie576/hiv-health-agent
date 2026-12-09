import os

from dotenv import load_dotenv


load_dotenv()


# =========================
# LLM 配置
# =========================

LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")
MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "deepseek-chat"
)


# =========================
# Embedding 配置
# =========================

SILICONFLOW_API_KEY = os.getenv(
    "SILICONFLOW_API_KEY"
)

EMBEDDING_BASE_URL = os.getenv(
    "EMBEDDING_BASE_URL",
    "https://api.siliconflow.cn/v1"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "BAAI/bge-m3"
)


# =========================
# 基础检查
# =========================

if not LLM_API_KEY:
    raise ValueError(
        "没有检测到 LLM_API_KEY"
    )


if not SILICONFLOW_API_KEY:
    raise ValueError(
        "没有检测到 SILICONFLOW_API_KEY"
    )