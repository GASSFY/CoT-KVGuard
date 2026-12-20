"""Serial queue, restart on failed or stalled worker, retain progress on disconnect."""
import fcntl
import json
import os
import subprocess
import sys
import time

from eval.aime_round1 import CONTROL, ROOT, METHODS, save, summarize


def log(*args):
    print(time.strftime("%F %T %Z"), *args, flush=True)


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    lock = (ROOT / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if CONTROL == "dist_e01":
        previous = ROOT.parent / "ours_k"
        log("waiting for Ours-K to release GPU")
        save(ROOT / "status.json", dict(state="waiting", dependency="ours_k"))
        with (previous / "queue.lock").open("a") as dependency:
            fcntl.flock(dependency, fcntl.LOCK_EX)
            if json.loads((previous / "status.json").read_text()).get("state") != "complete":
                raise RuntimeError("Ours-K stopped without completing")
    start = ROOT / "start.json"
    if not start.exists():
        save(start, dict(epoch=time.time(), local=time.strftime("%F %T %Z")))
    deadline = json.loads(start.read_text())["epoch"] + 36000
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    checkpoint = ROOT / "at_10h.json"
    status = ROOT / "status.json"
    for method in METHODS:
        for attempt in range(1, 5):
            if (ROOT/"stop_after_item").exists() or summarize()[method]["n"] == 60:
                break
            file = ROOT / (method + ".log")
            with file.open("a") as stream:
                proc = subprocess.Popen([sys.executable, "-u", "-m", "eval.aime_round1", method],
                                        stdout=stream, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
                log("start", method, attempt, proc.pid)
                began = time.time()
                while proc.poll() is None:
                    now = time.time()
                    age = now - max(began, file.stat().st_mtime)
                    save(status, dict(time=time.strftime("%F %T %Z"), worker=proc.pid,
                                      method=method, attempt=attempt, idle_seconds=round(age)))
                    if now >= deadline and not checkpoint.exists():
                        save(checkpoint, summarize())
                        log("10h snapshot saved")
                    if age > 600:
                        log("no log progress for 600s, restarting", proc.pid)
                        proc.terminate()
                        try:
                            proc.wait(20)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                        break
                    try:
                        proc.wait(15)
                    except subprocess.TimeoutExpired:
                        pass
            count = summarize()[method]["n"]
            log("exit", method, proc.returncode, count)
            if count == 60:
                break
            time.sleep(15 * attempt)
    report = summarize()
    state = "complete" if all(report[m]["n"]==60 for m in METHODS) else "incomplete"
    save(status, dict(time=time.strftime("%F %T %Z"), state=state))
    if not checkpoint.exists():
        save(checkpoint, report)
    log(state, report)
    if state != "complete":
        sys.exit(1)


if __name__ == "__main__":
    main()
