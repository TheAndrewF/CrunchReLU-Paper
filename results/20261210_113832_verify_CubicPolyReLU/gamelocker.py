import datetime
import subprocess
import sys
import time
from pathlib import Path

GOAL_SECONDS = 90 * 60  # 1 hour 30 minutes
POLL_INTERVAL = 5       # seconds between checks
STATE_FILE = Path(__file__).resolve().parent / "ai_gatekeeper.txt"

BLOCKED_PROCESSES = {
    "steam.exe",
    "epicgameslauncher.exe",
    "fortnitebootstrapper.exe",
    "fortniteclient-win64-shipping.exe",
    "fortniteclient-win64-shipping_eac_eos.exe",
    "fortnitelauncher.exe",
    "javaw.exe",
    "java.exe",
}


def today_str() -> str:
    return datetime.date.today().isoformat()


def load_state() -> tuple[str, float, bool]:
    today = today_str()
    if not STATE_FILE.exists():
        save_state(today, 0.0, False)
        return today, 0.0, False

    try:
        lines = STATE_FILE.read_text(encoding="utf-8").splitlines()
        saved_day = lines[0].strip()
        seconds = float(lines[1].strip())
        unlocked = lines[2].strip().lower() == "true"
    except (IndexError, ValueError, OSError):
        save_state(today, 0.0, False)
        return today, 0.0, False

    if saved_day != today:
        save_state(today, 0.0, False)
        return today, 0.0, False

    return saved_day, seconds, unlocked


def save_state(day: str, seconds: float, unlocked: bool) -> None:
    content = f"{day}\n{int(seconds)}\n{str(unlocked).lower()}\n"
    STATE_FILE.write_text(content, encoding="utf-8")


def get_running_processes() -> set[str]:
    try:
        output = subprocess.check_output(
            ["tasklist", "/FO", "CSV", "/NH"],
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except subprocess.SubprocessError:
        return set()

    running = set()
    for line in output.splitlines():
        parts = [p.strip('"') for p in line.split('","')]
        if parts and parts[0]:
            running.add(parts[0].lower())
    return running


def kill_process(exe_name: str) -> None:
    subprocess.run(
        ["taskkill", "/F", "/IM", exe_name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )


def main(mode: str) -> None:
    last_tick = time.monotonic()

    while True:
        day, seconds, unlocked = load_state()
        now = time.monotonic()
        elapsed = now - last_tick
        last_tick = now

        if mode == "research" and not unlocked:
            seconds += elapsed
            if seconds >= GOAL_SECONDS:
                seconds = float(GOAL_SECONDS)
                unlocked = True
            save_state(day, seconds, unlocked)

        if not unlocked:
            running = get_running_processes()
            for exe in BLOCKED_PROCESSES:
                if exe in running:
                    kill_process(exe)

        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    mode = sys.argv[1].lower() if len(sys.argv) > 1 else "watch"
    if mode not in {"watch", "research"}:
        raise SystemExit(1)
    main(mode)