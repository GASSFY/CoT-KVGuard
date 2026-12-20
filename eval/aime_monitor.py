"""Independent 10-hour observer. Never signals GPU jobs or writes their results."""
import fcntl
import json
import os
import subprocess
import sys
import time

from eval.aime_round1 import ROOT, METHODS, save


def main():
    deadline = json.loads((ROOT / "start.json").read_text())["epoch"] + 36000
    restarts = 0
    while True:
        status = json.loads((ROOT / "status.json").read_text())
        summary = json.loads((ROOT / "summary.json").read_text())
        now = time.time()
        counts = {m: summary[m]["n"] for m in METHODS}
        event = dict(local=time.strftime("%F %T %Z"), counts=counts, status=status)
        try:
            event["gpu"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                 "--format=csv,noheader"], text=True, timeout=12).strip()
        except (OSError, subprocess.SubprocessError):
            event["gpu"] = "unavailable"
        print(json.dumps(event), flush=True)
        if now >= deadline or status.get("state") == "complete":
            save(ROOT / "monitor_report.json", dict(event, results=summary))
            return
        if "state" not in status and restarts < 3:
            with (ROOT / "queue.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    # Both watcher and worker hold the lock while alive.
                    fcntl.flock(lock, fcntl.LOCK_UN)
                    restarts += 1
                    print("Lost both processes, resuming queue", restarts, flush=True)
                    subprocess.run(["screen", "-dmS", "kvguard_resume_"+str(os.getpid()),
                                    "-L", "-Logfile", str(ROOT / "watch.log"),
                                    sys.executable, "-u", "-m", "eval.aime_watch"], check=True)
        time.sleep(min(120, max(1, deadline - time.time())))


if __name__ == "__main__":
    main()
