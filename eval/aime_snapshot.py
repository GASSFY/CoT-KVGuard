"""Read-only evidence updates, with a separate pre-deadline snapshot in Beijing time."""
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

from eval.aime_evidence import ROOT

zone = timezone(timedelta(hours=8))
deadline = datetime(2026,12,19,tzinfo=zone)


def main():
    last = None
    while True:
        now = datetime.now(zone)
        status = json.loads((ROOT/"status.json").read_text())
        final = status.get("state") in ("complete","incomplete")
        remaining = (deadline-now).total_seconds()
        paths = list(ROOT.glob("*/*.json")) + list(ROOT.glob("*.json"))
        key = max(p.stat().st_mtime_ns for p in paths if p.name!="status.json")
        if key != last or final or remaining <= 60:
            result = subprocess.run([sys.executable,"-m","eval.aime_evidence"],
                                    capture_output=True,text=True)
            if result.returncode:
                print(now,result.stderr,flush=True)
            else:
                last = key
                report = f"{now.isoformat()}\n{result.stdout}"
                tmp = ROOT/"evidence.tmp"
                tmp.write_text(report)
                tmp.replace(ROOT/"evidence.txt")
                if 0 < remaining <= 60 or final and remaining > 0:
                    (ROOT/"before_deadline.txt").write_text(report)
        if final or remaining <= 0:
            return
        time.sleep(15 if remaining < 120 else 60)


if __name__=="__main__":
    main()
