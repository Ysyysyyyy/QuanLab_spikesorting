"""Concurrent PyQt5 subprocess job queue manager with tree-kill and BLAS thread capping."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PyQt5.QtCore import QObject, QThread, pyqtSignal

JOB_QUEUED = "Queued"
JOB_RUNNING = "Running"
JOB_DONE = "Done"
JOB_FAILED = "Failed"
JOB_CANCELLED = "Cancelled"

_PROGRESS_PATTERNS = (
    re.compile(r"(Tetrode\s+\d+\s*/\s*\d+)", re.IGNORECASE),
    re.compile(r"(\[\s*\d+\s*/\s*\d+\s*\][^\r\n]{0,40})"),
    re.compile(r"(Step\s+\d+(?:/\d+)?[^\r\n]{0,40})", re.IGNORECASE),
    re.compile(r"(\b\d{1,3}%\b)"),
)


@dataclass
class JobRecord:
    """State and streaming log buffer for one queued/running/finished subprocess job."""

    job_id: int
    title: str
    script_id: str
    script_path: Path
    argv: list[str]
    input_path: str = ""
    output_dir: str = ""
    status: str = JOB_QUEUED
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    return_code: int | None = None
    progress_hint: str = "等待中"
    log_lines: list[str] = field(default_factory=list)
    interactive_gui: bool = False
    cwd: Path | None = None

    @property
    def elapsed_sec(self) -> float:
        if self.started_at is None:
            return 0.0
        end = self.finished_at if self.finished_at is not None else time.time()
        return max(0.0, end - self.started_at)


def _extract_progress_hint(line: str) -> str | None:
    for pat in _PROGRESS_PATTERNS:
        m = pat.search(line)
        if m:
            return m.group(1).strip()
    return None


def _kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Terminate a subprocess and all child processes cleanly on Windows and POSIX."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=8,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


class SubprocessJobWorker(QThread):
    """Runs one Python script subprocess and streams stdout/stderr lines."""

    log_received = pyqtSignal(int, str)
    progress_updated = pyqtSignal(int, str)
    finished_job = pyqtSignal(int, int, bool)  # job_id, return_code, was_cancelled

    def __init__(
        self,
        record: JobRecord,
        *,
        thread_cap: int | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.record = record
        self.thread_cap = thread_cap
        self._proc: subprocess.Popen[str] | None = None
        self._cancelled = False

    def request_cancel(self) -> None:
        self._cancelled = True
        proc = self._proc
        if proc is not None:
            _kill_process_tree(proc)

    def run(self) -> None:
        cmd = [sys.executable, "-u", str(self.record.script_path), *self.record.argv]
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        if self.thread_cap is not None and self.thread_cap >= 1:
            cap = str(self.thread_cap)
            for var in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            ):
                env[var] = cap

        popen_kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "stdin": subprocess.DEVNULL,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
            "env": env,
        }
        if self.record.cwd is not None:
            popen_kwargs["cwd"] = str(self.record.cwd)
        if os.name == "nt" and not self.record.interactive_gui:
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        elif os.name != "nt":
            popen_kwargs["start_new_session"] = True

        self.log_received.emit(self.record.job_id, f"$ {' '.join(cmd)}")
        rc = -1
        try:
            self._proc = subprocess.Popen(cmd, **popen_kwargs)
            assert self._proc.stdout is not None
            for raw_line in self._proc.stdout:
                line = raw_line.rstrip("\r\n")
                self.log_received.emit(self.record.job_id, line)
                hint = _extract_progress_hint(line)
                if hint:
                    self.progress_updated.emit(self.record.job_id, hint)
                if self._cancelled:
                    break
            rc = self._proc.wait()
        except Exception as exc:
            self.log_received.emit(self.record.job_id, f"[GUI WORKER ERROR] {type(exc).__name__}: {exc}")
            rc = -1
        finally:
            if self._proc is not None and self._proc.stdout is not None:
                try:
                    self._proc.stdout.close()
                except Exception:
                    pass
            self._proc = None

        self.finished_job.emit(self.record.job_id, int(rc), bool(self._cancelled))


class JobQueueManager(QObject):
    """Multi-task concurrent subprocess queue with configurable worker slots."""

    job_added = pyqtSignal(int)
    job_updated = pyqtSignal(int)
    job_log = pyqtSignal(int, str)
    queue_summary_changed = pyqtSignal(int, int, int)  # queued, running, finished

    def __init__(self, max_concurrent: int = 2, auto_thread_cap: bool = True, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._max_concurrent = max(1, int(max_concurrent))
        self._auto_thread_cap = bool(auto_thread_cap)
        self._next_id = 1
        self._records: dict[int, JobRecord] = {}
        self._order: list[int] = []
        self._workers: dict[int, SubprocessJobWorker] = {}

    @property
    def max_concurrent(self) -> int:
        return self._max_concurrent

    @property
    def auto_thread_cap(self) -> bool:
        return self._auto_thread_cap

    def set_max_concurrent(self, n: int) -> None:
        self._max_concurrent = max(1, int(n))
        self.start_pending()

    def set_auto_thread_cap(self, enabled: bool) -> None:
        self._auto_thread_cap = bool(enabled)

    def list_jobs(self) -> list[JobRecord]:
        return [self._records[jid] for jid in self._order if jid in self._records]

    def get_job(self, job_id: int) -> JobRecord | None:
        return self._records.get(job_id)

    def running_count(self) -> int:
        return sum(1 for r in self._records.values() if r.status == JOB_RUNNING)

    def _compute_thread_cap(self) -> int | None:
        if not self._auto_thread_cap or self._max_concurrent <= 1:
            return None
        cpus = os.cpu_count() or 4
        return max(1, cpus // self._max_concurrent)

    def _emit_summary(self) -> None:
        q = sum(1 for r in self._records.values() if r.status == JOB_QUEUED)
        run = sum(1 for r in self._records.values() if r.status == JOB_RUNNING)
        fin = sum(1 for r in self._records.values() if r.status in (JOB_DONE, JOB_FAILED, JOB_CANCELLED))
        self.queue_summary_changed.emit(q, run, fin)

    def enqueue(
        self,
        *,
        title: str,
        script_id: str,
        script_path: Path,
        argv: list[str],
        input_path: str = "",
        output_dir: str = "",
        interactive_gui: bool = False,
        cwd: Path | None = None,
    ) -> int:
        jid = self._next_id
        self._next_id += 1
        rec = JobRecord(
            job_id=jid,
            title=title,
            script_id=script_id,
            script_path=Path(script_path),
            argv=list(argv),
            input_path=input_path,
            output_dir=output_dir,
            interactive_gui=interactive_gui,
            cwd=cwd,
        )
        self._records[jid] = rec
        self._order.append(jid)
        self.job_added.emit(jid)
        self._emit_summary()
        self.start_pending()
        return jid

    def start_pending(self) -> None:
        while self.running_count() < self._max_concurrent:
            next_rec = next(
                (self._records[jid] for jid in self._order if jid in self._records and self._records[jid].status == JOB_QUEUED),
                None,
            )
            if next_rec is None:
                break
            self._launch_record(next_rec)

    def _launch_record(self, rec: JobRecord) -> None:
        rec.status = JOB_RUNNING
        rec.started_at = time.time()
        rec.progress_hint = "运行中..."
        worker = SubprocessJobWorker(rec, thread_cap=self._compute_thread_cap(), parent=self)
        worker.log_received.connect(self._on_worker_log)
        worker.progress_updated.connect(self._on_worker_progress)
        worker.finished_job.connect(self._on_worker_finished)
        self._workers[rec.job_id] = worker
        self.job_updated.emit(rec.job_id)
        self._emit_summary()
        worker.start()

    def _on_worker_log(self, job_id: int, line: str) -> None:
        rec = self._records.get(job_id)
        if rec is None:
            return
        if len(rec.log_lines) > 15000:
            del rec.log_lines[:3000]
        rec.log_lines.append(line)
        self.job_log.emit(job_id, line)

    def _on_worker_progress(self, job_id: int, hint: str) -> None:
        rec = self._records.get(job_id)
        if rec is None:
            return
        rec.progress_hint = hint
        self.job_updated.emit(job_id)

    def _on_worker_finished(self, job_id: int, rc: int, was_cancelled: bool) -> None:
        rec = self._records.get(job_id)
        worker = self._workers.pop(job_id, None)
        if worker is not None:
            worker.wait(2000)
            worker.deleteLater()
        if rec is not None:
            rec.finished_at = time.time()
            rec.return_code = rc
            if was_cancelled:
                rec.status = JOB_CANCELLED
                rec.progress_hint = "已手动停止"
            elif rc == 0:
                rec.status = JOB_DONE
                rec.progress_hint = "完成 (exit 0)"
            else:
                rec.status = JOB_FAILED
                rec.progress_hint = f"失败 (exit {rc})"
            self.job_updated.emit(job_id)
        self._emit_summary()
        self.start_pending()

    def cancel_job(self, job_id: int) -> None:
        rec = self._records.get(job_id)
        if rec is None:
            return
        if rec.status == JOB_QUEUED:
            rec.status = JOB_CANCELLED
            rec.finished_at = time.time()
            rec.progress_hint = "已取消排队"
            self.job_updated.emit(job_id)
            self._emit_summary()
            return
        worker = self._workers.get(job_id)
        if worker is not None:
            rec.progress_hint = "正在停止..."
            self.job_updated.emit(job_id)
            worker.request_cancel()

    def cancel_all(self) -> None:
        for jid in list(self._order):
            rec = self._records.get(jid)
            if rec is not None and rec.status in (JOB_QUEUED, JOB_RUNNING):
                self.cancel_job(jid)

    def retry_job(self, job_id: int) -> int | None:
        rec = self._records.get(job_id)
        if rec is None:
            return None
        return self.enqueue(
            title=rec.title,
            script_id=rec.script_id,
            script_path=rec.script_path,
            argv=rec.argv,
            input_path=rec.input_path,
            output_dir=rec.output_dir,
            interactive_gui=rec.interactive_gui,
            cwd=rec.cwd,
        )

    def remove_finished(self) -> None:
        to_del = [
            jid
            for jid, rec in self._records.items()
            if rec.status in (JOB_DONE, JOB_FAILED, JOB_CANCELLED)
        ]
        for jid in to_del:
            self._records.pop(jid, None)
            if jid in self._order:
                self._order.remove(jid)
        self._emit_summary()

    def shutdown_all(self, timeout_ms: int = 4000) -> None:
        self.cancel_all()
        for worker in list(self._workers.values()):
            worker.wait(timeout_ms)
