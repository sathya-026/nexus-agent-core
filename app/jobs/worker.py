"""
Job worker. Runs inside the FastAPI process for now; it only depends on the
database and its handlers, so it can move to its own container unchanged.

Delivery is at-least-once: a job can run again after a crash, but only the
current lease holder can write its result.
"""
import asyncio
import logging
import os
import socket
import time
import uuid

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.observability import bind, event_fail, event_set, wide_event
from app.jobs import queue
from app.jobs.queue import Job
from app.jobs.types import JobHandler, PermanentJobError

logger = logging.getLogger(__name__)

_MAX_BACKOFF_S = 600


class Worker:
    def __init__(
        self,
        sessions: async_sessionmaker[AsyncSession],
        handlers: dict[str, JobHandler],
        *,
        concurrency: int = 2,
        reserved: dict[str, int] | None = None,
        poll_s: float = 2.0,
        lease_s: int = 30,
        timeout_s: int = 900,
        backoff_s: float = 10.0,
        shutdown_grace_s: float = 5.0,
    ) -> None:
        self.id = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"
        self._sessions = sessions
        self._handlers = handlers
        # Job types with slots of their own never wait behind other work. The rest share.
        reserved = reserved or {}
        shared = [t for t in handlers if t not in reserved]
        self._lanes: list[tuple[list[str], int, set[asyncio.Task]]] = [
            ([job_type], slots, set()) for job_type, slots in reserved.items()
        ] + [(shared, concurrency, set())]
        self._poll_s = poll_s
        self.lease_s = lease_s
        self._timeout_s = timeout_s
        self._backoff_s = backoff_s
        self._grace_s = shutdown_grace_s
        self._inline: set[asyncio.Task] = set()  # submitted by this process (live chat)
        self._stop = asyncio.Event()
        self._wake = asyncio.Event()
        self._loop: asyncio.Task | None = None

    def start(self) -> None:
        self._loop = asyncio.create_task(self._run())
        logger.info("job worker started", extra={
            "worker_id": self.id,
            "lanes": {",".join(types): slots for types, slots, _ in self._lanes},
        })

    def submit(self, job: Job, handler: JobHandler) -> asyncio.Task:
        """
        Run a job this process already holds (live chat). Same lease, heartbeat and
        release as a polled job, but it starts now and takes no concurrency slot.
        """
        task = asyncio.create_task(self._execute(job, handler))
        self._inline.add(task)
        task.add_done_callback(self._inline.discard)
        task.add_done_callback(self._log_crash)
        return task

    async def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._loop:
            await self._loop
        running = self._inline.union(*(tasks for _, _, tasks in self._lanes))
        if running:
            _, pending = await asyncio.wait(running, timeout=self._grace_s)
            for task in pending:
                task.cancel()  # _execute releases the job
            await asyncio.gather(*pending, return_exceptions=True)

    # ── Poll loop ────────────────────────────────────────────────────────────

    async def _run(self) -> None:
        next_reap = 0.0
        while not self._stop.is_set():
            self._wake.clear()
            try:
                if time.monotonic() >= next_reap:
                    await self._reap()
                    next_reap = time.monotonic() + self.lease_s / 2
                await self._fill()
            except Exception:
                logger.exception("job poll failed")
            if self._stop.is_set():
                break
            try:
                await asyncio.wait_for(self._wake.wait(), self._poll_s)
            except TimeoutError:
                pass

    async def _fill(self) -> None:
        for types, slots, running in self._lanes:
            while types and len(running) < slots and not self._stop.is_set():
                async with self._sessions() as db:
                    job = await queue.claim(db, self.id, types, self.lease_s)
                if job is None:
                    break
                task = asyncio.create_task(self._execute(job, self._handlers[job.type]))
                running.add(task)
                task.add_done_callback(self._done)

    def _done(self, task: asyncio.Task) -> None:
        for _, _, running in self._lanes:
            running.discard(task)
        self._wake.set()  # a slot is free
        self._log_crash(task)

    def _log_crash(self, task: asyncio.Task) -> None:
        if not task.cancelled() and task.exception():
            # The lease will expire and the job will be picked up again
            logger.error("job task crashed: %r", task.exception())

    # ── One job ──────────────────────────────────────────────────────────────

    async def _execute(self, job: Job, handler: JobHandler) -> None:
        bind(job_id=job.id, agent_id=job.agent_id, org_id=job.org_id,
             **({"request_id": job.request_id} if job.request_id else {}))

        async with wide_event(getattr(handler, "event_name", "job")):
            event_set(job_type=job.type, attempt=job.attempts, **job.input)
            stop_beat = asyncio.Event()
            work = asyncio.create_task(
                asyncio.wait_for(self._work(job, handler, stop_beat), self._timeout_s)
            )
            beat = asyncio.create_task(self._heartbeat(job, work, stop_beat))
            try:
                committed = await work
            except asyncio.CancelledError:
                if asyncio.current_task().cancelling():  # shutdown
                    work.cancel()
                    await asyncio.gather(work, return_exceptions=True)
                    async with self._sessions() as db:
                        await queue.release(db, job)
                    raise
                event_set(outcome="lease_lost")  # the heartbeat cancelled the work
                return
            except Exception as exc:
                event_fail(exc)
                await self._record_failure(job, handler, exc)
                return
            finally:
                beat.cancel()

            if committed:
                await self._after(job, handler, True, None)
            else:
                event_set(outcome="lease_lost")

    async def _work(self, job: Job, handler: JobHandler, stop_beat: asyncio.Event) -> bool:
        commit = await handler.run(job)
        async with self._sessions() as db:
            # Take the row first: if the lease is gone, write nothing
            if not await queue.mark_succeeded(db, job):
                return False
            # The row is now locked by this transaction, so no one can take the job.
            # A heartbeat from here on would only see it as finished.
            stop_beat.set()
            await commit(db)
            await db.commit()
        return True

    async def _heartbeat(self, job: Job, work: asyncio.Task, stop: asyncio.Event) -> None:
        while not stop.is_set():
            await asyncio.sleep(self.lease_s / 3)
            try:
                async with self._sessions() as db:
                    owned = await queue.heartbeat(db, job, self.lease_s)
            except Exception:
                logger.warning("job heartbeat failed", exc_info=True)
                continue
            if not owned and not stop.is_set():
                work.cancel()
                return

    async def _record_failure(self, job: Job, handler: JobHandler, exc: Exception) -> None:
        error = (str(exc) or type(exc).__name__)[:500]
        final = isinstance(exc, PermanentJobError) or job.attempts >= job.max_attempts
        async with self._sessions() as db:
            if final:
                owned = await queue.mark_failed(db, job, error)
                if owned:
                    await handler.on_failed(db, job, error)
            else:
                delay = min(self._backoff_s * 2 ** (job.attempts - 1), _MAX_BACKOFF_S)
                owned = await queue.mark_retry(db, job, error, delay)
                event_set(outcome="retry", retry_in_s=delay)
            await db.commit()
        if final and owned:
            await self._after(job, handler, False, error)

    async def _after(self, job: Job, handler: JobHandler, succeeded: bool, error: str | None) -> None:
        try:
            await handler.after(job, succeeded, error)
        except Exception:
            logger.warning("job follow-up failed", exc_info=True)

    # ── Recovery ─────────────────────────────────────────────────────────────

    async def _reap(self) -> None:
        """Requeue jobs from dead workers, or fail them once attempts run out."""
        failed: list[tuple[Job, JobHandler, str]] = []
        async with self._sessions() as db:
            for job in await queue.lock_expired(db):
                error = "Worker stopped responding (crash or restart)"
                handler = self._handlers.get(job.type)
                if job.attempts >= job.max_attempts:
                    await queue.mark_failed(db, job, error)
                    if handler:
                        await handler.on_failed(db, job, error)
                        failed.append((job, handler, error))
                else:
                    await queue.mark_retry(db, job, error, 0)
                logger.warning("job lease expired", extra={"job_id": job.id, "attempt": job.attempts})
            await queue.purge_succeeded(db)
            await db.commit()
        for job, handler, error in failed:
            await self._after(job, handler, False, error)
