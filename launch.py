"""Start both local services, wait for readiness and optionally open the browser."""
import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from settings import ROOT


def check_port(port):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))


def wait_ready(url, process):
    for _ in range(180):
        if process.poll() is not None:
            raise RuntimeError(f"Service exited ({process.returncode})")
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(.5)
    raise RuntimeError(f"Timeout waiting for {url}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--ui-port", type=int, default=8501)
    parser.add_argument("--api-port", type=int, default=8765)
    args = parser.parse_args()
    api_url = f"http://127.0.0.1:{args.api_port}"
    address = f"http://127.0.0.1:{args.ui_port}"
    if args.api_port == args.ui_port:
        raise ValueError("Choose two different ports")
    for port in (args.ui_port, args.api_port):
        check_port(port)
    children = []
    try:
        backend = subprocess.Popen([sys.executable, "-m", "uvicorn", "api:app", "--host", "127.0.0.1",
                                    "--port", str(args.api_port)], cwd=ROOT)
        children.append(backend)
        wait_ready(api_url + "/health", backend)
        frontend = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py",
                                     "--server.address=127.0.0.1", f"--server.port={args.ui_port}",
                                     "--server.headless=true", "--browser.gatherUsageStats=false"],
                                    cwd=ROOT, env={**os.environ, "MEDASSIST_API": api_url})
        children.append(frontend)
        wait_ready(address + "/_stcore/health", frontend)
        print("MedAssist: " + address + "  |  Ctrl+C to stop", flush=True)
        if not args.no_browser:
            webbrowser.open(address)
        while all(child.poll() is None for child in children):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=15)


if __name__ == "__main__":
    main()
