"""Start the local SciExtract viewer from Windows or a source checkout."""

import argparse
from http.client import HTTPConnection, HTTPException
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import webbrowser


HOST = "127.0.0.1"
HEALTH = "/_stcore/health"
BUNDLE_ROOT = Path(__file__).resolve().parent


def free_port() -> int:
    with socket.socket() as listener:
        listener.bind((HOST, 0))
        return listener.getsockname()[1]


def server_command(port: int) -> list[str]:
    command = [sys.executable]
    if not getattr(sys, "frozen", False):
        command.append(str(Path(__file__).resolve()))
    return [*command, "--serve", str(port)]


def is_ready(port: int) -> bool:
    connection = HTTPConnection(HOST, port, timeout=0.5)
    try:
        connection.request("GET", HEALTH)
        response = connection.getresponse()
        return response.status == 200 and response.read(16).strip() == b"ok"
    except (OSError, HTTPException):
        return False
    finally:
        connection.close()


def wait_until_ready(process: subprocess.Popen, port: int, timeout: float = 35.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        code = process.poll()
        if code is not None:
            raise RuntimeError(f"Сервер завершился при запуске. Код: {code}.")
        if is_ready(port) and process.poll() is None:
            return
        time.sleep(0.2)
    raise RuntimeError("Сервер SciExtract не ответил за отведённое время.")


def stop_server(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def verify_demo() -> None:
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(BUNDLE_ROOT / "app" / "main.py"), default_timeout=25).run()
    if app.exception:
        raise RuntimeError(f"Интерфейс не прошёл проверку запуска: {app.exception[0].message}")
    app.button(key="open_demo").click().run()
    for domain, expected in (("solar", "PCE"), ("rag", "Recall@3")):
        app.button(key="domain_" + domain).click().run()
        if app.exception:
            raise RuntimeError(f"Ошибка в демонстрационном корпусе {domain}: {app.exception[0].message}")
        if not app.dataframe or not app.dataframe[0].value["Показатель"].eq(expected).any():
            raise RuntimeError(f"В демонстрационном корпусе {domain} не найден показатель {expected}.")


def launch(*, check: bool = False, env: dict[str, str] | None = None) -> int:
    if not (BUNDLE_ROOT / "app" / "main.py").is_file():
        raise RuntimeError("Не найден интерфейс SciExtract. Распакуй весь каталог приложения.")
    port = free_port()
    process = subprocess.Popen(server_command(port), cwd=BUNDLE_ROOT, env=env)
    try:
        wait_until_ready(process, port)
        url = f"http://{HOST}:{port}"
        if check:
            verify_demo()
            print(f"SciExtract health check OK: {url}", flush=True)
            return 0
        print(f"SciExtract: {url}\nДля завершения нажми Ctrl+C.", flush=True)
        try:
            webbrowser.open(url)
        except (webbrowser.Error, OSError):
            pass  # The console already shows the address for manual opening.
        return process.wait()
    except KeyboardInterrupt:
        return 0
    finally:
        stop_server(process)


def serve(port: int) -> None:
    try:
        from streamlit.web.cli import main as streamlit_main
    except ImportError as error:
        raise RuntimeError("Не удалось загрузить Streamlit. Проверь зависимости или распакуй весь дистрибутив.") from error
    streamlit_main(args=[
        "run", str(BUNDLE_ROOT / "app" / "main.py"),
        "--global.developmentMode=false",
        f"--server.address={HOST}", f"--server.port={port}",
        "--server.headless=true", "--browser.gatherUsageStats=false",
        "--server.fileWatcherType=none", "--server.runOnSave=false",
        "--server.baseUrlPath=",
    ], prog_name="streamlit", standalone_mode=False)


def main(argv: list[str] | None = None) -> int:
    if sys.platform == "win32":
        # Windows pipes can default to a legacy code page even on x64 systems.
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure") and not stream.isatty():
                stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="SciExtract")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check startup without opening the browser")
    mode.add_argument("--serve", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--engine-project", type=Path, help="project checkout containing cli.py")
    parser.add_argument("--engine-python", type=Path, help="Python executable for the full project")
    parser.add_argument("--uploads-dir", type=Path, help="folder for saved PDFs and their databases")
    args = parser.parse_args(argv)
    overrides = {
        name: str(path.expanduser().absolute())
        for name, path in (
            ("SCIEXTRACT_ENGINE_PROJECT", args.engine_project),
            ("SCIEXTRACT_ENGINE_PYTHON", args.engine_python),
            ("SCIEXTRACT_UPLOADS_DIR", args.uploads_dir),
        ) if path is not None
    }
    try:
        if args.serve is not None:
            os.environ.update(overrides)
            serve(args.serve)
            return 0
        return launch(check=args.check, env={**os.environ, **overrides} if overrides else None)
    except (OSError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
