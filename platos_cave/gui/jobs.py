import queue
import sys
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TextIO


@dataclass
class Job:
    id: int
    kind: str  # "monitor" | "register"
    title: str
    status: str = "queued"  # queued | running | done | failed
    result: Any = None
    error: str = ""
    submitted: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    chunks: list[str] = field(default_factory=list)

    def log(self, tail: int = 400) -> str:
        """The job's printed output, last `tail` lines; progress bars are collapsed to their latest state."""
        # tqdm redraws a line by writing '\r' then the new text, so only the text after the last '\r' is current
        lines = [line.rsplit("\r", 1)[-1] for line in "".join(self.chunks).split("\n")]
        return "\n".join(lines[-tail:])

    def duration(self) -> str:
        """Wall time so far (or in total), as m:ss."""
        if self.started is None:
            return ""
        seconds = int((self.finished or time.time()) - self.started)
        return f"{seconds // 60}:{seconds % 60:02d}"


class ThreadRoutedStream:
    def __init__(self, stream: TextIO):
        """Stands in for sys.stdout/sys.stderr: text written while a job runs on this thread also goes to its log."""
        self.stream = stream
        self.local = threading.local()

    def write(self, text: str) -> int:
        """Write to the real stream, and to the current thread's job if it has one."""
        job = getattr(self.local, "job", None)
        if job is not None:
            job.chunks.append(text)
        return self.stream.write(text)

    def flush(self) -> None:
        self.stream.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.stream, name)


class JobRunner:
    def __init__(self):
        """Runs submitted jobs one at a time on a background thread, so only one model is ever on the GPU."""
        self.jobs: dict[int, Job] = {}
        self.queue: queue.Queue[tuple[Job, Callable[[], Any]]] = queue.Queue()
        self.streams = [ThreadRoutedStream(sys.stdout), ThreadRoutedStream(sys.stderr)]
        sys.stdout, sys.stderr = self.streams
        threading.Thread(target=self._work, daemon=True).start()

    def submit(self, kind: str, title: str, fn: Callable[[], Any]) -> Job:
        """Queue `fn`; its return value becomes the job's result."""
        job = Job(len(self.jobs) + 1, kind, title)
        self.jobs[job.id] = job
        self.queue.put((job, fn))
        return job

    def _work(self) -> None:
        """Take jobs off the queue forever, recording each one's log, result or error."""
        while True:
            job, fn = self.queue.get()
            for stream in self.streams:
                stream.local.job = job
            job.status, job.started = "running", time.time()
            try:
                job.result = fn()
                job.status = "done"
            except Exception as error:  # noqa: BLE001 -- any failure is the job's, not the worker's
                job.chunks.append(traceback.format_exc())
                job.status, job.error = "failed", f"{type(error).__name__}: {error}"
            finally:
                job.finished = time.time()
                for stream in self.streams:
                    stream.local.job = None

    def rows(self) -> list[dict[str, Any]]:
        """One row per job, newest first, for a jobs table."""
        return [
            {"job": j.id, "kind": j.kind, "title": j.title, "status": j.status, "time": j.duration(), "error": j.error}
            for j in reversed(self.jobs.values())
        ]

    def queued_ahead(self, job: Job) -> int:
        """How many jobs will run before this one."""
        return sum(1 for j in self.jobs.values() if j.id < job.id and j.status in ("queued", "running"))
