"""
Key performance indicators, computed from an event log.
[contract — Product 5 reports live KPIs with these same definitions]

Definitions
-----------
response time
    ``delivered.t - order_created.t`` for a delivered order [s].
on time
    delivered no later than the order's deadline (creation + the
    urgency's response target).
served / failed
    every order ends ``delivered`` or ``order_failed``; the run drains
    until one of the two happens.
coverage
    delivered on time / created, per urgency and overall (orders created
    after the warm-up).
utilisation
    share of the run an aircraft spends in an active state (preparing,
    waiting, flying, holding, servicing). Swapping and charging are
    reported separately; idle and maintenance are not utilisation.
queue length
    orders created but not yet assigned, time-averaged and maximum.
energy
    Wh drawn from the cells per landing (leg energy plus holding),
    summed per day and per delivery.
battery cycles
    equivalent full cycles: the depth of discharge summed over swaps and
    recharges, per day.

Replications are summarised with a mean and a Student-t confidence
interval (:func:`summarise`).
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from .events import EventLog, EventType

ACTIVE = ("preparing", "waiting", "flying", "holding", "servicing")
STATES = ("idle",) + ACTIVE + ("swapping", "charging", "maintenance")
URGENCIES = ("emergency", "urgent", "routine")


def aircraft_state_times(log: EventLog, t_end: float = None) -> Dict[str, Dict[str, float]]:
    """Seconds each aircraft spends in each state over [0, t_end]."""
    t_end = t_end if t_end is not None else log.meta.get("t_end",
                                                         max(e.t for e in log))
    last: Dict[str, tuple] = {}
    out: Dict[str, Dict[str, float]] = {}
    for e in sorted((e for e in log if e.aircraft_id and "state" in e.data),
                    key=lambda e: e.t):
        aid = e.aircraft_id
        if aid in last:
            t0, s0 = last[aid]
            out.setdefault(aid, {})
            out[aid][s0] = out[aid].get(s0, 0.0) + (e.t - t0)
        last[aid] = (e.t, e.data["state"])
    for aid, (t0, s0) in last.items():
        out.setdefault(aid, {})
        out[aid][s0] = out[aid].get(s0, 0.0) + max(t_end - t0, 0.0)
    return out


def _pct(x: Sequence[float], q: float) -> float:
    return float(np.percentile(x, q)) if len(x) else float("nan")


def compute_kpis(log: EventLog, window: Tuple[float, float] = None) -> dict:
    """All KPIs of one run. ``window`` (s) restricts the order KPIs to
    orders created inside it (e.g. an incident); fleet KPIs stay whole-run."""
    meta = log.meta
    warm = float(meta.get("warmup_s", 0.0))
    dur = float(meta.get("duration_s", 86400.0))
    t_end = float(meta.get("t_end", dur))
    days = max(dur - warm, 1.0) / 86400.0
    lo, hi = window if window else (warm, dur)

    cancelled = {e.order_id for e in log.of_type(EventType.ORDER_CANCELLED)}
    created = {e.order_id: e for e in log.of_type(EventType.ORDER_CREATED)
               if lo <= e.t < hi and warm <= e.t < dur
               and e.order_id not in cancelled}
    delivered = {e.order_id: e for e in log.of_type(EventType.DELIVERED)
                 if e.order_id in created}
    failed = {e.order_id: e for e in log.of_type(EventType.ORDER_FAILED)
              if e.order_id in created}

    by_u: Dict[str, dict] = {}
    for u in URGENCIES + ("all",):
        ids = [i for i, e in created.items()
               if u == "all" or e.data.get("urgency") == u]
        rts = [delivered[i].t - created[i].t for i in ids if i in delivered]
        on = [i for i in ids if i in delivered and delivered[i].data.get("on_time")]
        by_u[u] = {
            "created": len(ids), "delivered": len(rts),
            "failed": sum(i in failed for i in ids),
            "late": sum(i in delivered and not delivered[i].data.get("on_time")
                        for i in ids),
            "response_mean_min": float(np.mean(rts) / 60) if rts else float("nan"),
            "response_p50_min": _pct(rts, 50) / 60,
            "response_p95_min": _pct(rts, 95) / 60,
            "response_max_min": (max(rts) / 60) if rts else float("nan"),
            "on_time_share": len(on) / len(ids) if ids else float("nan"),
        }

    st = aircraft_state_times(log, t_end)
    util = {a: sum(v.get(s, 0.0) for s in ACTIVE) / t_end for a, v in st.items()}
    per_base: Dict[str, List[float]] = {}
    for a, u in util.items():
        per_base.setdefault(a.split("#")[0], []).append(u)

    # Queue length: +1 at creation, -1 at assignment or failure.
    steps = []
    for e in log.of_type(EventType.ORDER_CREATED):
        steps.append((e.t, +1))
    seen = set()
    for e in log.of_type(EventType.ORDER_ASSIGNED, EventType.ORDER_FAILED):
        if e.order_id not in seen:
            seen.add(e.order_id)
            steps.append((e.t, -1))
    steps.sort()
    q, qmax, area, tp = 0, 0, 0.0, 0.0
    for t, d in steps:
        area += q * (t - tp)
        q += d
        qmax = max(qmax, q)
        tp = t
    area += q * max(t_end - tp, 0.0)

    lands = log.of_type(EventType.LANDING)
    e_wh = sum(e.data.get("energy_wh", 0.0) for e in lands)
    cyc = sum(e.data.get("cycle", 0.0)
              for e in log.of_type(EventType.BATTERY_SWAP_START, EventType.CHARGE_START)
              if e.aircraft_id)
    n_del = sum(v["delivered"] for k, v in by_u.items() if k != "all")
    return {
        "by_urgency": by_u,
        "orders_per_day": by_u["all"]["created"] / days,
        "coverage": by_u["all"]["on_time_share"],
        "unserved_share": (by_u["all"]["failed"] / by_u["all"]["created"]
                           if by_u["all"]["created"] else float("nan")),
        "utilisation_mean": float(np.mean(list(util.values()))) if util else 0.0,
        "utilisation_by_aircraft": util,
        "utilisation_by_base": {b: float(np.mean(v)) for b, v in per_base.items()},
        "state_seconds": st,
        "queue_mean": area / t_end if t_end else 0.0,
        "queue_max": qmax,
        "energy_wh_per_day": e_wh / days,
        "energy_wh_per_delivery": e_wh / n_del if n_del else float("nan"),
        "battery_cycles_per_day": cyc / days,
        "flights": len(lands),
        "cancelled": len(cancelled),
        "t_end_s": t_end,
    }


def flat(k: dict) -> Dict[str, float]:
    """The scalar KPIs of :func:`compute_kpis`, flattened for tables."""
    out = {}
    for u, v in k["by_urgency"].items():
        for m, x in v.items():
            out[f"{u}.{m}"] = x
    for m in ("orders_per_day", "coverage", "unserved_share",
              "utilisation_mean", "queue_mean", "queue_max",
              "energy_wh_per_day", "energy_wh_per_delivery",
              "battery_cycles_per_day", "flights"):
        out[m] = k[m]
    return out


def _t95(n: int) -> float:
    # Student-t 97.5 % quantile; scipy is a core dependency.
    from scipy.stats import t
    return float(t.ppf(0.975, max(n - 1, 1)))


def summarise(runs: Iterable[dict]) -> Dict[str, dict]:
    """Mean and 95 % CI half-width of every scalar KPI over replications."""
    flats = [flat(k) for k in runs]
    out = {}
    for key in flats[0]:
        x = np.array([f[key] for f in flats], float)
        x = x[np.isfinite(x)]
        n = len(x)
        if n == 0:
            out[key] = {"mean": float("nan"), "ci95": float("nan"), "n": 0}
            continue
        m = float(x.mean())
        h = (_t95(n) * float(x.std(ddof=1)) / math.sqrt(n)) if n > 1 else float("nan")
        out[key] = {"mean": m, "ci95": h, "n": n}
    return out


def order_records(log: EventLog) -> List[dict]:
    """One row per created order: who asked, what, how urgent, when it was
    created, assigned, delivered (None if never) and from which base."""
    rec: Dict[str, dict] = {}
    for e in log.of_type(EventType.ORDER_CREATED):
        d = e.data
        rec[e.order_id] = {"id": e.order_id, "t_created": e.t,
                           "requester": e.facility_id,
                           "pickup": d.get("pickup_id"),
                           "dropoff": d.get("dropoff_id"),
                           "type": d.get("order_type"),
                           "urgency": d.get("urgency"),
                           "t_assigned": None, "t_delivered": None,
                           "aircraft": None, "on_time": False, "failed": False}
    for e in log.of_type(EventType.ORDER_ASSIGNED):
        r = rec.get(e.order_id)
        if r and r["t_assigned"] is None:
            r["t_assigned"], r["aircraft"] = e.t, e.aircraft_id
    for e in log.of_type(EventType.DELIVERED):
        r = rec.get(e.order_id)
        if r:
            r["t_delivered"] = e.t
            r["on_time"] = bool(e.data.get("on_time"))
    for e in log.of_type(EventType.ORDER_FAILED):
        r = rec.get(e.order_id)
        if r:
            r["failed"] = True
            r["fail_reason"] = e.data.get("reason", "")
    for r in rec.values():
        r["response_s"] = (r["t_delivered"] - r["t_created"]
                           if r["t_delivered"] is not None else None)
        r["base"] = r["aircraft"].split("#")[0] if r["aircraft"] else None
    return list(rec.values())


def by_requester(records: Sequence[dict], urgency: str = None) -> Dict[str, dict]:
    """Delivered share, on-time share and response percentiles per
    requesting facility (pooled over whatever runs ``records`` holds)."""
    g: Dict[str, List[dict]] = {}
    for r in records:
        if urgency is None or r["urgency"] == urgency:
            g.setdefault(r["requester"], []).append(r)
    out = {}
    for fid, rs in g.items():
        rt = [r["response_s"] for r in rs if r["response_s"] is not None]
        out[fid] = {"orders": len(rs),
                    "delivered_share": len(rt) / len(rs),
                    "on_time_share": sum(r["on_time"] for r in rs) / len(rs),
                    "response_p50_min": _pct(rt, 50) / 60,
                    "response_p95_min": _pct(rt, 95) / 60,
                    "failed_reasons": sorted({r.get("fail_reason", "")
                                              for r in rs if r["failed"]})}
    return out
