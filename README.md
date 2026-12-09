# HIV Health Agent

基于 LangGraph、FastAPI 和 RAG 的 HIV 健康教育咨询原型，支持知识问答、多轮澄清、结构化暴露风险评估与会话状态管理。

## 功能与结构

- `app/agent/`：意图规划、条件路由、澄清、工具调用和回答生成。
- `app/rag/`：知识加载、片段切分、远程向量嵌入、余弦召回和 LLM 重排。
- `app/tools/risk_assessment.py`：确定性风险分层工具。
- `app/prompt/`：规划与回答提示词。
- `data/hiv_knowledge/`：用于检索的 UTF-8 知识文本。
- `tests/`：离线回归测试及历史手动集成脚本。
- `evals/`：重排对比脚本和评估样例，使用说明见该目录 README。

## 本地启动

建议 Python 3.11+。从仓库根目录执行（PowerShell）：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
# 编辑 .env，填写自己的 LLM_API_KEY 和 SILICONFLOW_API_KEY。
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

模型名称与服务地址可以在 `.env` 中调整，须与自己的服务商配置一致。在线问答与知识向量化需要网络和有效密钥，可能产生服务商费用。

访问 `http://127.0.0.1:8000/docs` 查看接口：

- `GET /health`：健康检查。
- `POST /chat`：请求包含 `thread_id`、`message`；返回 `answer`、`intent`、`risk_result`、`risk_params` 等字段。

请求示例：

```json
{"thread_id":"demo-001","message":"HIV 有哪些传播途径？"}
```

同一对话使用相同 `thread_id`；独立对话应使用不同 ID。当前检查点保存在内存中，服务重启后不会保留。

## 验证

不调用在线模型的回归测试：

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_rag_pipeline.py -q
```

`tests/test_risk_tool.py` 等历史脚本主要打印示例结果，并非完整断言测试。部分历史集成脚本依赖远程服务；`test_skills.py` 引用当前目录中不存在的 `app.skills`，因此不能把全目录 pytest 视为已经通过。

## 项目边界

本项目是健康教育与工程演示原型，不用于诊断或替代专业医疗服务。知识文本需要持续进行专业审阅；仓库整理不代表医学内容已经核验。当前 API 未实现用户认证、访问控制和生产部署所需的隐私保护，启动示例仅监听本机。

真实密钥、会话数据库、缓存、运行产物和个人简历不纳入版本控制。上传前请继续检查新增文件中是否含有个人或敏感信息。
