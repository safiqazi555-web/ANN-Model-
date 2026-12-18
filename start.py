from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parent
URL = "http://127.0.0.1:7860"


def main():
    print("\nANN Flask Project - Starting...\n")
    print("Step 1/2: Installing/checking required libraries...")
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")],
        cwd=ROOT,
    )
    if result.returncode != 0:
        input("\nInstallation failed. Check your internet connection. Press Enter to close...")
        return

    print("\nStep 2/2: Starting the website...")
    server = subprocess.Popen([sys.executable, str(ROOT / "app.py")], cwd=ROOT)
    try:
        for _ in range(40):
            if server.poll() is not None:
                raise RuntimeError("Flask stopped before the website became available.")
            try:
                urllib.request.urlopen(URL, timeout=1)
                break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("Website did not start. Port 7860 may already be in use.")

        webbrowser.open(URL)
        print(f"\nWebsite opened: {URL}")
        print("Keep this terminal open while using the website. Press Ctrl+C to stop it.\n")
        server.wait()
    except KeyboardInterrupt:
        print("\nStopping website...")
        server.terminate()
        server.wait()
    except Exception as exc:
        print(f"\nError: {exc}")
        if server.poll() is None:
            server.terminate()
        input("Press Enter to close...")


if __name__ == "__main__":
    main()
