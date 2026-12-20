"""Start NexusMind with optional local-only access or development reload."""
import argparse
import getpass
import os
from pathlib import Path
import sys
import warnings
from threading import Thread
from urllib.parse import urlsplit
from fastapi import HTTPException
from model_settings import saved_key, LOOPBACK, OFFICIAL, check_console_key


def _read_key():
    with warnings.catch_warnings():
        warnings.simplefilter("error", getpass.GetPassWarning)
        return getpass.getpass("请输入模型 API Key（输入隐藏，不写入文件）: ").strip()


def _enable_model_from_console(on_change=None):
    """Enable the model in this process without pausing local PDF and notebook access."""
    try:
        key = _read_key()
    except (EOFError, KeyboardInterrupt, getpass.GetPassWarning):
        key = ""
    if os.getenv("DEEPSEEK_API_KEY", "").strip():
        print("已通过网页启用模型，沿用网页设置。", flush=True)
    elif key:
        try:
            key, model = check_console_key(key, os.getenv("DEEPSEEK_BASE_URL", OFFICIAL),
                                           os.getenv("DEEPSEEK_MODEL", "deepseek-flash"))
        except HTTPException as error:
            print(f"模型未启用。{error.detail} 可在网页“配置模型”中重试。", flush=True)
            return
        if os.getenv("DEEPSEEK_API_KEY", "").strip():
            return  # The web UI finished configuring a key during verification.
        if on_change:
            on_change(key, model)
        else:
            os.environ["DEEPSEEK_MODEL"] = model
            os.environ["DEEPSEEK_API_KEY"] = key
        print(f"已启用 {model}。请在网页刷新配置。", flush=True)
    else:
        print("继续使用本地功能。可在科研工作台中点击“配置模型”。", flush=True)


def configure(argv=None):
    parser = argparse.ArgumentParser(description="启动 NexusMind 后端，密钥仅保存在进程环境中。")
    parser.add_argument("--api-key", help="模型 API Key；省略时读取 DEEPSEEK_API_KEY 或隐藏输入")
    parser.add_argument("--model", help="模型名称；默认读取 DEEPSEEK_MODEL")
    parser.add_argument("--base-url", help="模型 API 地址；默认读取 DEEPSEEK_BASE_URL")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，默认 127.0.0.1")
    parser.add_argument("--port", type=int, default=8001, help="监听端口，默认 8001")
    parser.add_argument("--data-dir", help="文献和数据库目录，默认 backend/data")
    startup = parser.add_mutually_exclusive_group()
    startup.add_argument("--local-first", action="store_true", help="先开放本地阅读和笔记，在终端等待输入模型密钥")
    startup.add_argument("--reload", action="store_true", help="开发模式，后端源码更新时重新加载服务")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("端口必须介于 1 和 65535 之间")
    model = (args.model if args.model is not None else os.getenv("DEEPSEEK_MODEL", "deepseek-flash")).strip()
    base_url = (args.base_url if args.base_url is not None else os.getenv(
        "DEEPSEEK_BASE_URL", "https://api.deepseek.com")).strip().rstrip("/")
    try:
        parsed = urlsplit(base_url)
        valid_url = (parsed.scheme in {"http", "https"} and bool(parsed.hostname)
                     and parsed.username is None and parsed.password is None
                     and not parsed.query and not parsed.fragment)
    except ValueError:
        valid_url = False
    if not model:
        parser.error("模型名称不能为空")
    if not valid_url:
        parser.error("API 地址需要是有效的 HTTP(S) 地址，不能包含凭据、查询参数或片段")
    key = (args.api_key if args.api_key is not None else os.getenv("DEEPSEEK_API_KEY", "")).strip()
    if args.api_key is not None and not key:
        parser.error("API Key 不能为空")
    if not key and args.host in LOOPBACK:
        key = saved_key(base_url)
    if not key and not args.local_first:
        if not sys.stdin.isatty():
            parser.error("非交互环境请通过 DEEPSEEK_API_KEY 或 --api-key 提供密钥")
        try:
            # Fail rather than fall back to visible input if this console cannot hide it.
            key = _read_key()
        except (EOFError, KeyboardInterrupt, getpass.GetPassWarning):
            parser.error("无法完成隐藏输入，请通过 DEEPSEEK_API_KEY 提供密钥")
        if not key:
            parser.error("API Key 不能为空")
        try:
            key, model = check_console_key(key, base_url, model)
        except HTTPException as error:
            parser.error(error.detail)
    os.environ["DEEPSEEK_API_KEY"] = key
    os.environ["DEEPSEEK_MODEL"] = model
    os.environ["DEEPSEEK_BASE_URL"] = base_url
    if args.data_dir:
        os.environ["RAG_DATA_DIR"] = str(Path(args.data_dir).expanduser().resolve())
    return args


def main(argv=None):
    args = configure(argv)
    import uvicorn

    backend = str(Path(__file__).resolve().parent)
    options = {}
    application = "app:app"
    if args.reload:
        options.update(reload=True, reload_dirs=[backend], reload_excludes=[".venv", "venv", "data"])
    if args.local_first and not os.environ.get("DEEPSEEK_API_KEY") and sys.stdin.isatty():
        # Finish loading the index before prompting so its logs don't cover the prompt.
        from app import app as application, _update_deepseek
        print(f"NexusMind 正在启动本地服务 http://{args.host}:{args.port}，请保持此窗口打开。", flush=True)
        print("可在科研工作台点击“配置模型”，或在本窗口输入 DeepSeek 密钥并按回车。", flush=True)
        Thread(target=_enable_model_from_console, args=(_update_deepseek,),
               name="console-model-key", daemon=True).start()
        options.update(log_level="warning", access_log=False)
    uvicorn.run(application, host=args.host, port=args.port, workers=1, app_dir=backend, **options)


if __name__ == "__main__":
    main()
