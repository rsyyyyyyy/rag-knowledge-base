"""Common workbench and PDF request policy. No implicit retries or cross-provider fallback."""
import re

from fastapi import HTTPException
from openai import APIConnectionError, APIStatusError, APITimeoutError

from model_settings import official, FLASH, OFFICIAL, record_generation


def _response_options(messages, structured):
    """The official Responses API uses flat image URLs and a distinct output format."""
    inputs = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            parts = []
            for part in content:
                if part["type"] == "text":
                    parts.append({"type": "input_text", "text": part["text"]})
                elif part["type"] == "image_url":
                    parts.append({"type": "input_image", "image_url": part["image_url"]["url"]})
                else:
                    raise ValueError("unsupported input")
            content = parts
        inputs.append({"role": message["role"], "content": content})
    format_options = {"text": {"format": {"type": "json_object"}}} if structured else {}
    return {"input": inputs, "reasoning": {"effort": "none"}, **format_options}


def _options(client, model, messages, structured, minimal):
    """Only set DeepSeek-specific options for its official endpoint."""
    options = {}
    endpoint = str(getattr(client, "base_url", "")).rstrip("/")
    if (not minimal and endpoint == OFFICIAL and model == "deepseek-flash"
            and callable(getattr(getattr(client, "responses", None), "create", None))):
        return _response_options(messages, structured)
    if official(endpoint) and model in FLASH and not minimal:
        options["extra_body"] = {"thinking": {"type": "disabled"}}
        if structured:
            options["response_format"] = {"type": "json_object"}
    return {"messages": messages, **options}


def complete(client, model, messages, *, structured=False, minimal=False):
    text, _ = complete_with_usage(client, model, messages, structured=structured, minimal=minimal)
    return text


def complete_with_usage(client, model, messages, *, structured=False, minimal=False, output_limit=None):
    options = _options(client, model, messages, structured, minimal)
    if output_limit:
        options["max_output_tokens" if "input" in options else "max_tokens"] = output_limit
    route = "Responses" if "input" in options else "Chat Completions"
    endpoint = str(getattr(client, "base_url", ""))
    try:
        text, response = _complete(client, model, options)
        if not text:
            raise ValueError("empty response")
    except Exception as error:
        record_generation(endpoint, route, error)
        raise
    record_generation(endpoint, route)
    return text, getattr(getattr(response, "usage", None), "total_tokens", 0) or 0


def _complete(client, model, options):
    if "input" in options:
        response = client.responses.create(model=model, **options)
        if response.status == "incomplete":
            raise ValueError("truncated response")
        if response.status != "completed" or not response.output_text:
            raise ValueError("empty response")
        return response.output_text.strip(), response
    response = client.chat.completions.create(model=model, **options)
    if not getattr(response, "choices", None):
        raise ValueError("missing choices")
    choice = response.choices[0]
    if getattr(choice, "finish_reason", None) == "length":
        raise ValueError("truncated response")
    text = getattr(choice.message, "content", None)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty response")
    return text.strip(), response


async def stream_completion(client, model, messages, *, minimal=False):
    """Yield only answer text. Never count reasoning or keepalives as progress."""
    options = _options(client, model, messages, False, minimal)
    responses = "input" in options
    create = client.responses.create if responses else client.chat.completions.create
    endpoint = str(getattr(client, "base_url", ""))
    route = "Responses 流式" if responses else "Chat Completions 流式"
    stream = None
    emitted = False
    try:
        stream = await create(model=model, stream=True, **options)
        async for event in stream:
            if responses:
                if event.type == "response.output_text.delta" and event.delta:
                    emitted = True
                    yield event.delta
                elif event.type == "response.output_text.done" and not emitted and event.text:
                    emitted = True
                    yield event.text
                elif event.type == "response.completed":
                    if not emitted and event.response.output_text:
                        emitted = True
                        yield event.response.output_text
                    if not emitted:
                        raise ValueError("empty response")
                    record_generation(endpoint, route)
                    return
                elif event.type == "response.incomplete":
                    raise ValueError("truncated response")
                elif event.type in ("response.failed", "error"):
                    raise ValueError("failed response")
            elif event.choices:
                choice = event.choices[0]
                if choice.delta and choice.delta.content:
                    emitted = True
                    yield choice.delta.content
                if choice.finish_reason == "stop":
                    if not emitted:
                        raise ValueError("empty response")
                    record_generation(endpoint, route)
                    return
                if choice.finish_reason == "length":
                    raise ValueError("truncated response")
                if choice.finish_reason:
                    raise ValueError("failed response")
        # A socket close is not a successful completion.
        raise ValueError("interrupted response")
    except Exception as error:
        record_generation(endpoint, route, error)
        raise
    finally:
        if stream is not None:
            await stream.close()


def generation_error(error):
    """Return diagnostic categories only. Provider error bodies may contain credentials."""
    if isinstance(error, APIStatusError):
        status = error.status_code
        body = error.body if isinstance(error.body, dict) else {}
        if isinstance(body.get("error"), dict):
            body = body["error"]
        message = str(body.get("message") or "")
        detail = {
            400: "上游服务未接受请求。请在“配置模型”中测试短消息，并检查连接方式。",
            401: "模型密钥无效，请检查后端配置。",
            402: "模型账户余额不足。",
            403: "当前账户没有访问权限，请检查所选模型。",
            404: "模型服务未找到接口或模型，请核对后端的模型名称和 API 地址。",
            408: "请求上传超时，请检查代理或缩小选区。",
            413: "请求体过大，请缩小选区或精简材料。",
            422: "模型服务不接受当前请求格式。",
            429: "模型服务限流，请稍后再试。",
        }.get(status, "模型服务未能完成请求。")
        if status in (400, 422):
            reason = " ".join(str(body.get(k, "")) for k in ("message", "param", "type", "code"))
            reason = f"{reason} {error.message} {error.code} {error.param}".lower()
            if re.search(r"invalid.*key|authentication|unauthorized|authorization|bearer|api.key.{0,12}invalid", reason):
                detail = "模型身份验证失败，请在“配置模型”中重新验证密钥。"
            elif re.search(r"proxy|gateway|bad request.*nginx|invalid header", reason) or "text/html" in error.response.headers.get("content-type", ""):
                detail = "收到网关或请求头错误，请检查连接方式与代理设置。"
            elif re.search(r"image_url|image input|vision|multimodal|unsupported.*image|图片格式|图像输入", reason):
                detail = "此服务不接受当前图片，请检查视觉模型支持的格式，或缩小选区后再试。"
            elif re.search(r"unknown model|unsupported model|no available channel|invalid model|model.{0,32}(?:not found|does not exist|invalid|unavailable|not exist|not supported)|"
                         r"model_not_found|invalid[_ ]model|no such model|模型不存在", reason):
                detail = "当前模型不可用，请核对后端的模型名称和访问权限。"
            elif re.search(r"max_tokens|context.length|too.long|too.many.tokens|上下文长度", reason):
                detail = "请求超出模型的长度限制，请缩短输入后再试。"
            elif re.search(r"response_format|json_object|json schema|thinking|reasoning.effort|unknown field|unsupported parameter", reason):
                detail = "模型不支持当前输出或思考参数，请尝试兼容模式。"
            elif re.search(r"balance|insufficient.quota|余额不足", reason):
                detail = "当前账户余额或配额不足。"
            elif re.search(r"content[_ ]filter|sensitive|safety|blocked by|内容审查|敏感", reason):
                detail = "模型服务拒绝了输入内容，可直接使用本地中文导读。"
            elif re.search(r"invalid json|deserialize|parse.*body|invalid.*payload|malformed", reason):
                detail = "模型服务无法解析请求体，请核对 API 地址和兼容协议。"
            elif not body:
                detail = "未收到模型接口的标准错误信息，请在“配置模型”中检查连接方式和密钥。"
        # DeepSeek may put its request UUID in the message rather than the header.
        # Whitelist fixed fields only. A free-form error may echo a key or paper text.
        code = body.get("code") or body.get("type")
        if isinstance(code, str) and code in {"invalid_request_error", "invalid_request", "bad_request",
                "invalid_parameter", "invalid_api_key", "authentication_error", "model_not_found",
                "context_length_exceeded", "content_filter", "insufficient_quota", "invalid_image"}:
            detail += f" 错误码 {code}。"
        param = str(body.get("param") or "")
        if re.fullmatch(r"(?:messages|model|input|thinking|reasoning|response_format|text|stream|max_tokens|max_output_tokens)"
                        r"(?:\[\d{1,3}\]|\.(?:type|role|text|content|image_url|url|format|effort)){0,7}", param):
            detail += f" 参数 {param}。"
        request_id = error.response.headers.get("x-request-id", "")
        if not request_id:
            match = re.search(r"request[_ -]?id\s*[:=]\s*([a-f0-9-]{36})\b", message, re.I)
            request_id = match[1] if match else ""
        suffix = f" 请求编号 {request_id}" if re.fullmatch(r"[a-fA-F0-9-]{12,64}", request_id) else ""
        return f"模型接口返回 HTTP {status}。{detail}{suffix}"
    if isinstance(error, APITimeoutError):
        return "模型响应超时。"
    if isinstance(error, APIConnectionError):
        return "无法连接模型服务，请检查网络和后端的 API 地址。"
    if isinstance(error, HTTPException) and error.status_code == 503:
        return "模型未配置或暂不可用。"
    if isinstance(error, ValueError):
        if str(error) == "truncated response":
            return "模型回复被截断，请减少材料或缩小选区。"
        if str(error) == "empty response":
            return "模型没有返回可展示的正文，请检查模型配置或重试。"
        if str(error) == "interrupted response":
            return "模型连接提前中断，未收到完整回答。"
        if str(error) == "failed response":
            return "模型服务中止了生成，请检查模型配置或尝试兼容模式。"
        if str(error) == "missing items":
            return "模型未按要求返回分析条目，请精简材料后再试。"
    return "模型没有返回完整的结果。"
