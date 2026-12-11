"""
Async optimisation of unseen origin-destination pairs (Product 5 §5.1).

When an order needs a leg the table lacks, the engine answers at once
with a straight-line estimate and hands the pair(s) to :class:`JobManager`.
By default the jobs run RAPTOR's real planner — the same
``_plan_pair`` the Product 4 leg-table build uses (screening, A* seed,
differential evolution, safety fallback), on a process pool initialised
with the table's own configuration, and cached on disk under the same
input hash — so a job's result is exactly the entry a table rebuild
would produce.

Results are applied on the engine's thread at the next clock advance
(:meth:`JobManager.poll`): the estimate is replaced with
``LegTable.add`` and an ``assignment_updated`` event goes to every order
that used it.
"""

from __future__ import annotations

import concurrent.futures as cf
import itertools
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple


@dataclass
class Job:
    id: str
    pairs: List[Tuple[str, str]]
    futures: List[cf.Future]
    submitted_wall: float
    order_ids: List[str] = field(default_factory=list)
    finished_wall: Optional[float] = None
    applied: bool = False
    error: str = ""

    @property
    def status(self) -> str:
        if self.applied:
            return "failed" if self.error else "done"
        if all(f.done() for f in self.futures):
            return "running"      # done in the pool, not yet applied
        if any(f.running() for f in self.futures):
            return "running"
        return "queued"

    def to_dict(self) -> dict:
        return {"job_id": self.id, "status": self.status, "pairs": self.pairs,
                "submitted_wall": self.submitted_wall,
                "finished_wall": self.finished_wall,
                "wall_time_s": (round(self.finished_wall - self.submitted_wall, 3)
                                if self.finished_wall else None),
                "order_ids": self.order_ids, "error": self.error}


class JobManager:
    """``planner``: ``None`` for RAPTOR's planner on a process pool, or a
    callable ``(a_rec, b_rec) -> result dict`` (the ``_plan_pair`` result
    format) run on a thread pool — for tests and quick demos."""

    def __init__(self, planner: Callable = None, workers: int = 2,
                 cache_dir=None):
        self.planner = planner
        self.workers = workers
        self.cache_dir = cache_dir
        self.jobs: Dict[str, Job] = {}
        self._ex: Optional[cf.Executor] = None
        self._ids = itertools.count(1)
        self._cfg = None
        self._fp = None

    # ── pool ───────────────────────────────────────────────────────────
    def _executor(self, legs) -> cf.Executor:
        if self._ex is not None:
            return self._ex
        if self.planner is not None:
            self._ex = cf.ThreadPoolExecutor(max_workers=self.workers)
            return self._ex
        from raptor.network.leg_table import (LegTableConfig, _worker_init,
                                              input_fingerprint)
        c = dict(legs.meta.get("config") or {})
        if not c:
            c = {"vehicle_id": legs.vehicle_id, "ceiling_m": legs.ceiling_m,
                 "enforce_agl_ceiling": bool(legs.meta.get("agl_enforced", False)),
                 "payload_classes": tuple(legs.payload_classes),
                 "wind_cases": tuple(legs.meta.get("wind_cases", ["calm"]))}
        known = set(LegTableConfig.__dataclass_fields__)
        c = {k: v for k, v in c.items() if k in known}
        c["payload_classes"] = tuple(c.get("payload_classes", legs.payload_classes))
        c["wind_cases"] = tuple(c.get("wind_cases", ("calm",)))
        self._cfg = LegTableConfig(**c)
        self._fp = input_fingerprint(self._cfg)
        self._ex = cf.ProcessPoolExecutor(max_workers=self.workers,
                                          initializer=_worker_init,
                                          initargs=(self._cfg.to_dict(),))
        return self._ex

    def _task(self, legs, a: dict, b: dict):
        ex = self._executor(legs)
        if self.planner is not None:
            return ex.submit(self.planner, a, b)
        from pathlib import Path
        from raptor.network.leg_table import DEFAULT_CACHE, _pair_hash, _plan_pair
        h = _pair_hash(self._fp, self._cfg, a, b)
        cache = Path(self.cache_dir or DEFAULT_CACHE) / f"{h}.json"
        return ex.submit(_plan_pair, (a, b, str(cache), h))

    # ── API ────────────────────────────────────────────────────────────
    def submit(self, engine, pairs: List[Tuple[str, str]]) -> str:
        jid = f"job-{next(self._ids):05d}"
        recs = {i: engine._rec(engine._node(i)) for p in pairs for i in p}
        futs = [self._task(engine.legs, recs[a], recs[b]) for a, b in pairs]
        self.jobs[jid] = Job(jid, list(pairs), futs, time.time())
        return jid

    def attach(self, job_id: str, order_id: str) -> None:
        self.jobs[job_id].order_ids.append(order_id)

    def poll(self, engine) -> List[str]:
        """Apply every finished job; returns their ids."""
        done = []
        for j in self.jobs.values():
            if j.applied or not all(f.done() for f in j.futures):
                continue
            results, errs = [], []
            for f in j.futures:
                try:
                    results.append(f.result())
                except Exception as e:                # reported, not fatal
                    errs.append(f"{type(e).__name__}: {e}")
            j.finished_wall = time.time()
            j.error = "; ".join(errs)
            engine.apply_job_result(j.id, results, j.order_ids)
            j.applied = True
            done.append(j.id)
        return done

    def wait(self, engine, job_id: str = None, timeout: float = None) -> None:
        js = [self.jobs[job_id]] if job_id else list(self.jobs.values())
        cf.wait([f for j in js for f in j.futures], timeout=timeout)
        self.poll(engine)

    def status(self, job_id: str) -> dict:
        return self.jobs[job_id].to_dict()

    def shutdown(self) -> None:
        if self._ex is not None:
            self._ex.shutdown(wait=False, cancel_futures=True)
            self._ex = None
