"""Check report for T18: every check is PASS / FAIL / ERROR / SKIP / INFO and the run goes on. Standard library only (three environments)."""

from __future__ import annotations

import json
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path


class Report:
    """
    with rep.check("A2 ours = official") as r:
        r["detail"] = ...        # anything JSON-able, printed and saved
        r["ok"] = a == b         # leave out for an INFO row
    """

    def __init__(self, path: str):
        self.path, self.rows = Path(path), []
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _cuda():
        torch = sys.modules.get("torch")
        if torch is None or not torch.cuda.is_available():
            return None
        torch.cuda.init()      # reset_peak_memory_stats fails on a GPU that was never used
        return torch.cuda

    @contextmanager
    def check(self, name: str):
        row, cuda, t0 = {"check": name}, self._cuda(), time.time()
        print(f"\n── {name}", flush=True)
        if cuda:
            for d in range(cuda.device_count()):
                cuda.reset_peak_memory_stats(d)
        try:
            yield row
            ok = row.pop("ok", None)
            row["status"] = row.get("status") or ("INFO" if ok is None else "PASS" if ok else "FAIL")
        except Exception as e:                                         # one broken check must not stop the long run
            row.update(status="ERROR", error=f"{type(e).__name__}: {e}"[:2000], traceback=traceback.format_exc()[-4000:])
            traceback.print_exc()
            if cuda and "out of memory" in str(e).lower():
                cuda.empty_cache()
        row["seconds"] = round(time.time() - t0, 1)
        if cuda:
            row["peak_GiB"] = [round(cuda.max_memory_allocated(d) / 2 ** 30, 2) for d in range(cuda.device_count())]
        self.rows.append(row)
        self.path.write_text(json.dumps(self.rows, indent=1, default=str))
        print(f"   {row['status']}  {json.dumps({k: v for k, v in row.items() if k not in ('check', 'status', 'traceback')}, default=str)}",
              flush=True)

    def skip(self, name: str, why: str):
        with self.check(name) as r:
            r.update(status="SKIP", detail=why)
