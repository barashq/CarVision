"""Запуск сервера только на этом компьютере. Один экземпляр на папку."""
import asyncio
import http.client
import msvcrt
import os
from pathlib import Path
import socket
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs"
STOP = LOG / "stop.flag"
ADDRESS = LOG / "address.txt"
HOST = "127.0.0.1"
APP = ROOT / "application/app.py"


def local_only(event, args):
    # Ограничение касается только этого процесса, настройки Windows не меняются.
    if event in {"socket.connect", "socket.bind", "socket.sendto"}:
        address = args[-1]
        host = address[0] if isinstance(address, tuple) else address
    elif event in {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"}:
        host = args[0]
    else:
        return
    if host not in (HOST, "::1", "localhost", None):
        raise PermissionError(f"Внешняя сеть отключена для CarVision ({host})")


def health(port):
    conn = http.client.HTTPConnection(HOST, port, timeout=1)
    try:
        conn.request("GET", "/_stcore/health")
        response = conn.getresponse()
        return response.status == 200 and response.read().strip() == b"ok"
    except OSError:
        return False
    finally:
        conn.close()


def open_page(url):
    print("Откройте в браузере", url, flush=True)
    if os.environ.get("CARVISION_NO_BROWSER") != "1":
        try:
            os.startfile(url)
        except OSError:
            print("Не удалось открыть браузер автоматически. Скопируйте адрес выше.")


async def serve():
    from streamlit.web import bootstrap
    from streamlit import config
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    bootstrap.load_config_options({
        "server.address": HOST, "server.port": port, "server.headless": True,
        "server.fileWatcherType": "none", "server.enableAgentApi": False,
        "browser.gatherUsageStats": False, "browser.serverAddress": HOST,
        "browser.serverPort": port, "global.developmentMode": False,
        "client.toolbarMode": "minimal", "server.showEmailPrompt": False,
    })
    config._server_mode = "starlette-managed"
    bootstrap.prepare_streamlit_environment(str(APP))
    server = bootstrap.Server(str(APP), False)
    await server.start()
    try:
        for _ in range(100):
            if await asyncio.to_thread(health, port):
                break
            await asyncio.sleep(0.1)
        else:
            raise RuntimeError("Сервер не ответил на проверку готовности.")
        url = f"http://{HOST}:{port}/"
        ADDRESS.write_text(url, encoding="ascii")
        print("Для завершения запустите STOP.bat в этой папке.")
        open_page(url)
        while not STOP.exists():
            await asyncio.sleep(0.3)
    finally:
        server.stop()
        await asyncio.wait_for(server.stopped, timeout=15)


def main():
    os.chdir(ROOT)
    LOG.mkdir(exist_ok=True)
    stopping = "--stop" in sys.argv
    with (LOG / "instance.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            if stopping:
                STOP.touch()
                print("Отправлен запрос на остановку CarVision.")
            elif ADDRESS.exists():
                port = int(ADDRESS.read_text(encoding="ascii").split(":")[-1].strip("/"))
                open_page(f"http://{HOST}:{port}/")
            else:
                print("CarVision уже запускается.")
            return
        if stopping:
            print("CarVision уже остановлен.")
            return
        STOP.unlink(missing_ok=True)
        ADDRESS.unlink(missing_ok=True)
        print("Запускается CarVision. Дождитесь открытия браузера...", flush=True)
        sys.addaudithook(local_only)
        os.environ["USERPROFILE"] = str(LOG)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
        required = [APP, ROOT / "application/inference.py", ROOT / "models/best.pth",
                    ROOT / "results/efficientnet_b0/report.txt",
                    ROOT / "results/efficientnet_b0/confusion_matrix.png"]
        for name in ("main", "experiment2", "resnet18", "efficientnet_b0"):
            required.extend(ROOT / "results" / name / f"{metric}.png" for metric in ("loss", "accuracy"))
        for metric in ("train_loss", "train_accuracy", "val_loss", "val_accuracy"):
            required.append(ROOT / "results/comparison4" / f"{metric}.png")
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(f"Нет файла {path.relative_to(ROOT)}. Распакуйте архив заново.")
        try:
            import inference
            asyncio.run(serve())
        finally:
            STOP.unlink(missing_ok=True)
            ADDRESS.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        LOG.mkdir(exist_ok=True)
        sys.stderr = (LOG / "errors.log").open("a", encoding="utf-8", buffering=1)
        main()
    except KeyboardInterrupt:
        pass
    except Exception as error:
        print("Ошибка CarVision:", error, flush=True)
        print(time.ctime(), file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
