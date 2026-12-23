"""Local, opt-in DeepSeek configuration. Never return credentials in API responses."""
import json
import os
import re
from threading import Lock
from urllib.parse import urlsplit
from urllib.request import getproxies, proxy_bypass

import httpx
from fastapi import APIRouter, HTTPException, Request
from openai import APIError, OpenAI
from starlette.concurrency import run_in_threadpool

try:
    import win32cred
    from pywintypes import error as CredentialError
except ImportError:
    win32cred = None
    CredentialError = OSError

TARGET = "NexusMind/https://api.deepseek.com"
OFFICIAL = "https://api.deepseek.com"
LOOPBACK = {"localhost", "127.0.0.1", "::1"}
FLASH = ("deepseek-flash", "deepseek-v4-flash")
_lock = Lock()
_last_check = ""
_direct = False
_last_generation = ""


def normalized_key(value):
    """Accept common copy/paste wrappers but never transmit terminal control characters."""
    key = value.strip()
    if len(key) > 1 and key[0] == key[-1] and key[0] in "\"'":
        key = key[1:-1].strip()
    key = re.sub(r"^(?:authorization:\s*)?bearer\s+", "", key, flags=re.I).strip()
    if not 8 <= len(key) <= 512 or not key.isascii() or any(ord(c) < 33 or ord(c) > 126 for c in key):
        raise HTTPException(422, "密钥不完整或包含空格、控制字符。请在网页“配置模型”中重新粘贴完整密钥。")
    return key


def official(url):
    return url.rstrip("/") in {OFFICIAL, OFFICIAL + "/v1"}


def transport_options(url, *, asynchronous=False):
    """Apply the user's connection choice to the official API only."""
    if not _direct or not official(url):
        return {}
    from openai import DefaultAsyncHttpxClient, DefaultHttpxClient
    client = DefaultAsyncHttpxClient if asynchronous else DefaultHttpxClient
    return {"http_client": client(trust_env=False, follow_redirects=False)}


def record_generation(url, protocol, error=None):
    """Keep one sanitized transport outcome in memory, never the prompt or response body."""
    global _last_generation
    if not official(url):
        return
    from model_completion import generation_error
    outcome = generation_error(error) if error is not None else "模型已返回正文。"
    _last_generation = f"{protocol} · {outcome}"


def saved_key(url):
    if not win32cred or not official(url):
        return ""
    try:
        entry = win32cred.CredRead(TARGET, win32cred.CRED_TYPE_GENERIC, 0)
        blob = entry["CredentialBlob"]
        return (blob if isinstance(blob, str) else blob.decode("utf-16-le")).strip()
    except (CredentialError, OSError, UnicodeError, KeyError):
        return ""


def _remember(key):
    if not win32cred:
        raise HTTPException(409, "本机无法使用 Windows 凭据管理器，请取消勾选后再试。")
    try:
        win32cred.CredWrite({
            "Type": win32cred.CRED_TYPE_GENERIC, "TargetName": TARGET, "UserName": "DeepSeek",
            # pywin32 expects Unicode on write and returns UTF-16LE bytes on read.
            "CredentialBlob": key, "Persist": win32cred.CRED_PERSIST_LOCAL_MACHINE,
        }, 0)
    except (CredentialError, OSError, TypeError):
        raise HTTPException(503, "Windows 凭据保存失败，请取消勾选后再试。") from None


def _forget():
    if win32cred:
        try:
            win32cred.CredDelete(TARGET, win32cred.CRED_TYPE_GENERIC, 0)
        except (CredentialError, OSError) as error:
            if getattr(error, "winerror", None) != 1168:
                raise HTTPException(503, "Windows 凭据删除失败，请检查凭据管理器。") from None


def _check_local(request, *, deepseek=True):
    # The rest of this desktop app supports CORS. Credential changes are strictly
    # local, including when Vite proxies requests to the backend.
    origin = request.headers.get("origin", "")
    try:
        parsed = urlsplit(origin)
        local = (request.client and request.client.host in LOOPBACK and request.url.hostname in LOOPBACK
                 and parsed.scheme in ("http", "https") and parsed.hostname in LOOPBACK
                 and not parsed.username and not parsed.password and not parsed.path
                 and not parsed.query and not parsed.fragment and parsed.port is not None
                 and request.headers.get("sec-fetch-site", "same-origin") in {"same-site", "same-origin"}
                 and request.headers.get("x-nexusmind-settings") == "1")
    except ValueError:
        local = False
    if not local:
        raise HTTPException(403, "仅允许在本机 NexusMind 网页配置模型。")
    if deepseek and not official(os.getenv("DEEPSEEK_BASE_URL", OFFICIAL)):
        raise HTTPException(409, "当前使用自定义服务地址，请在后端配置密钥。")


def _verified_model(key, configured):
    """Validate the account on explicit submission, without sending a paper or generating an answer."""
    key = normalized_key(key)
    try:
        response = httpx.get(OFFICIAL + "/models", headers={"Authorization": "Bearer " + key},
                             timeout=12, follow_redirects=False, trust_env=not _direct)
    except (httpx.RequestError, ValueError):
        raise HTTPException(502, "无法连接 DeepSeek，请检查网络或代理。原设置未改变。") from None
    if response.status_code == 400:
        raise HTTPException(400, "查询 DeepSeek 型号时已返回 HTTP 400，尚未发送论文。请检查密钥格式、代理和网络。")
    if response.status_code in (401, 403):
        raise HTTPException(401, "DeepSeek 拒绝了此密钥，请检查密钥与账户权限。")
    if response.status_code != 200:
        raise HTTPException(502, f"DeepSeek 获取型号失败（HTTP {response.status_code}），原设置未改变。")
    try:
        models = {row["id"] for row in response.json()["data"] if isinstance(row.get("id"), str)}
    except (ValueError, TypeError, KeyError, AttributeError):
        raise HTTPException(502, "模型列表格式异常，请检查代理设置。") from None
    if configured in models:
        return configured
    if configured in FLASH:
        for alias in FLASH:
            if alias in models:
                return alias
    raise HTTPException(409, "该账户未列出所选模型，请核对模型 ID 与账户权限。")


async def settings_payload(request):
    # Read manually: FastAPI's default validation errors may echo credentials.
    if request.headers.get("content-type", "").split(";")[0] != "application/json":
        raise HTTPException(415, "请求格式错误。")
    content = bytearray()
    async for part in request.stream():
        if len(content) + len(part) > 4096:
            raise HTTPException(413, "配置请求过长。")
        content.extend(part)
    try:
        payload = json.loads(content)
    except (ValueError, RecursionError):
        raise HTTPException(422, "配置格式错误。") from None
    if not isinstance(payload, dict):
        raise HTTPException(422, "配置格式错误。")
    return payload


def model_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[\w./:+@-]{1,160}", value.strip()):
        raise HTTPException(422, "请填写有效的模型 ID，长度不超过 160 个字符。")
    return value.strip()


def check_console_key(value, url, model):
    """Interactive prompts and the web UI use the same non-generating model check."""
    global _last_check
    if not official(url):
        return value, model
    try:
        key = normalized_key(value)
        selected = _verified_model(key, model)
    except HTTPException as error:
        _last_check = error.detail
        raise
    _last_check = ""
    return key, selected


def create_settings_router(on_change):
    router = APIRouter(prefix="/api/models/deepseek", tags=["模型设置"])

    @router.get("")
    def status():
        url = os.getenv("DEEPSEEK_BASE_URL", OFFICIAL)
        configured = bool(os.getenv("DEEPSEEK_API_KEY", "").strip())
        return {"official": official(url), "can_remember": bool(win32cred),
                "model": os.getenv("DEEPSEEK_MODEL", FLASH[0]),
                "remembered": bool(saved_key(url)), "configured": configured,
                "configuration_error": _last_check if not configured and official(url) else "",
                "direct": _direct, "last_generation": _last_generation if official(url) else "",
                "proxy_detected": bool({"https", "all"} & getproxies().keys()) and not proxy_bypass("api.deepseek.com")}

    @router.post("/connection")
    def connection(request: Request, direct: bool):
        global _direct, _last_generation
        _check_local(request)
        with _lock:
            _direct = direct
            _last_generation = ""
        return status()

    @router.post("/probe")
    def probe(request: Request):
        """One explicit, fixed, non-document generation using the same structured output path."""
        from model_completion import complete, generation_error

        _check_local(request)
        with _lock:
            key = os.getenv("DEEPSEEK_API_KEY", "").strip()
            model = os.getenv("DEEPSEEK_MODEL", FLASH[0])
            url = os.getenv("DEEPSEEK_BASE_URL", OFFICIAL)
        if not key:
            raise HTTPException(503, "请先验证并启用模型。")
        try:
            with OpenAI(api_key=key, base_url=url, timeout=30, max_retries=0, **transport_options(url)) as client:
                result = complete(client, model, [{"role": "user", "content":
                    '请仅返回这个 json 对象 {"ok":true}'}], structured=True)
        except (APIError, TypeError, ValueError, AttributeError, OSError) as error:
            raise HTTPException(502, generation_error(error)) from None
        try:
            if json.loads(result).get("ok") is True:
                return {"ok": True}
        except (ValueError, AttributeError):
            pass
        raise HTTPException(502, "模型可连接，但未按要求返回 JSON。请尝试精简材料重新生成。")

    def enable(key, remember, requested):
        global _last_check, _last_generation
        with _lock:
            key = normalized_key(key)
            model = _verified_model(key, requested)
            if remember:
                _remember(key)
            elif saved_key(OFFICIAL):
                _forget()
            on_change(key, model)
            _last_check = ""
            _last_generation = ""
            return {"model": model, "remembered": remember}

    @router.post("")
    async def configure(request: Request):
        _check_local(request)
        payload = await settings_payload(request)
        if (not isinstance(payload.get("key"), str)
                or not isinstance(payload.get("remember", False), bool)):
            raise HTTPException(422, "请填写密钥与保存选项。")
        requested = model_name(payload.get("model", os.getenv("DEEPSEEK_MODEL", FLASH[0])))
        return await run_in_threadpool(enable, payload["key"].strip(), payload.get("remember", False), requested)

    @router.delete("")
    def forget(request: Request):
        global _last_generation, _last_check
        _check_local(request)
        with _lock:
            _forget()
            on_change("", os.getenv("DEEPSEEK_MODEL", FLASH[0]))
            _last_generation = _last_check = ""
        return {"configured": False, "remembered": False}

    return router
