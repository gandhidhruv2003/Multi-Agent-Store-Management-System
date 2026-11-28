import os
import subprocess
import sys
import time

TRIES = int(os.getenv("DB_WAIT_TRIES", "30"))
PAUSE_S = 2

def build_database() -> None:
    for i in range(1, TRIES + 1):
        r = subprocess.run([sys.executable, "seed_db.py"], capture_output=True, text=True)
        if r.returncode == 0:
            print(r.stdout.strip(), flush=True)
            return
        print(f"database not ready (try {i}/{TRIES}): {(r.stderr.strip().splitlines() or ['unknown error'])[-1]}", flush=True)
        time.sleep(PAUSE_S)
    sys.exit("could not reach or build the database. Check DATABASE_URL and that postgres is running.")

if __name__ == "__main__":
    build_database()
    os.execvp(sys.executable, [sys.executable, "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", os.getenv("PORT", "8000"), "--proxy-headers", "--forwarded-allow-ips", "*"])
    