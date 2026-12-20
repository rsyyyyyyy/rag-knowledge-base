"""Answer model settings. Credentials stay in this process and are never returned."""
import hashlib
import os
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from llm import ModelSpec, register_answer_model
from model_settings import LOOPBACK, _check_local, model_name, normalized_key, settings_payload

router = APIRouter(prefix="/api/models", tags=["模型设置"])
PROVIDERS = {
    "openai": ("OpenAI", "https://api.openai.com/v1"),
    "qwen": ("通义千问", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    "moonshot": ("Kimi", "https://api.moonshot.cn/v1"),
}


def _endpoint(value):
    if isinstance(value, str) and 0 < len(value) <= 512 and "\\" not in value and not any(c.isspace() for c in value):
        try:
            url = urlsplit(value)
            if (url.hostname and url.port != 0 and url.username is None and url.password is None
                    and not url.query and not url.fragment and "?" not in value and "#" not in value
                    and (url.scheme == "https" or (url.scheme == "http" and url.hostname in LOOPBACK))
                    and not url.path.rstrip("/").endswith(("/chat/completions", "/models", "/responses"))):
                return value.rstrip("/")
        except ValueError:
            pass
    raise HTTPException(422, "请填写 HTTPS 服务根地址（如 https://example.com/v1），不要附加接口名、参数或密钥。本机服务可使用 HTTP。")


def _check_model(spec):
    local = spec.provider == "ollama"
    url = spec.base_url.removesuffix("/v1") + "/api/tags" if local else spec.base_url + "/models"
    headers = {} if local else {"Authorization": "Bearer " + spec.api_key}
    try:
        response = httpx.get(url, headers=headers, timeout=12, follow_redirects=False)
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        raise HTTPException(502, "无法连接模型服务。请检查服务地址、网络或本地 Ollama 是否启动。") from None
    if response.status_code in (401, 403):
        raise HTTPException(401, "服务拒绝了密钥，请核对 API Key 和账号权限。")
    if response.status_code != 200:
        raise HTTPException(502, f"无法获取模型列表（HTTP {response.status_code}）。请检查服务地址和模型列表权限。")
    try:
        body = response.json()
        rows = body["models" if local else "data"]
        if not isinstance(rows, list):
            raise ValueError()
        names = {row.get("name") or row.get("model") if local else row.get("id") for row in rows}
    except (ValueError, TypeError, KeyError, AttributeError):
        raise HTTPException(502, "模型列表格式异常，请检查服务地址。") from None
    if spec.model not in names and not (local and spec.model + ":latest" in names):
        raise HTTPException(409, "未找到该模型。请核对模型 ID、账号权限或本地已安装的模型名称。")


@router.post("/answer")
async def configure_answer(request: Request):
    _check_local(request, deepseek=False)
    body = await settings_payload(request)
    provider = body.get("provider")
    model = model_name(body.get("model"))
    key = body.get("key", "")
    if not isinstance(provider, str) or not isinstance(key, str):
        raise HTTPException(422, "请检查服务商和密钥。")
    if provider == "ollama":
        label = "本地"
        base = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/") + "/v1"
        key = "ollama"
    elif provider == "custom":
        base = _endpoint(body.get("base_url"))
        label = urlsplit(base).hostname
        key = normalized_key(key)
    elif provider in PROVIDERS:
        label, base = PROVIDERS[provider]
        key = normalized_key(key)
    else:
        raise HTTPException(422, "请选择受支持的服务商或自定义兼容服务。")
    # A change of endpoint must not repoint a saved selection to a different server.
    identifier = provider + ":" + model
    if provider in ("custom", "openai"):
        identifier = provider + ":" + hashlib.sha256(base.encode()).hexdigest()[:12] + ":" + model
    spec = ModelSpec(identifier, f"{label} · {model}", provider, model, base, key)
    if not (provider == "custom" and body.get("skip_list") is True):
        await run_in_threadpool(_check_model, spec)
    register_answer_model(spec)
    return spec.public()
