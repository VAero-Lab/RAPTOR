"""
The emulation clock (Product 5 §5.2): one clock for the whole service.

Two modes:

* ``realtime`` — emulation time advances at ``speed`` x wall time
  (k = 1, 10, 60, ...), for a human watching the viewer. A driver
  (``raptor_service.app``) calls :meth:`EmulationClock.target` a few
  times a second and advances the engine to it.
* ``afap`` — as fast as possible: nothing advances by itself; the caller
  steps or runs to a time (headless validation).

The clock holds no events: the engine's simulator does. Every timestamp
in the API and the event stream is emulation time.
"""

from __future__ import annotations

import time
from typing import Callable, Optional


class EmulationClock:
    def __init__(self, mode: str = "afap", speed: float = 60.0,
                 wall: Callable[[], float] = time.monotonic):
        if mode not in ("realtime", "afap"):
            raise ValueError(f"unknown clock mode {mode!r}")
        self.mode = mode
        self.speed = float(speed)
        self._wall = wall
        self.t = 0.0                    # emulation time the engine is at
        self.running = False
        self._anchor_wall: Optional[float] = None
        self._anchor_t = 0.0

    def start(self) -> None:
        if not self.running:
            self.running = True
            self._anchor_wall, self._anchor_t = self._wall(), self.t

    def pause(self) -> None:
        if self.running:
            self.t = self.target()
            self.running = False
            self._anchor_wall = None

    def set_speed(self, k: float) -> None:
        if k <= 0:
            raise ValueError("speed must be > 0")
        if self.running:
            self.t = self.target()
            self._anchor_wall, self._anchor_t = self._wall(), self.t
        self.speed = float(k)

    def set_mode(self, mode: str) -> None:
        if mode not in ("realtime", "afap"):
            raise ValueError(f"unknown clock mode {mode!r}")
        self.pause()
        self.mode = mode

    def target(self) -> float:
        """Where emulation time should be now."""
        if self.mode == "realtime" and self.running and self._anchor_wall is not None:
            return self._anchor_t + (self._wall() - self._anchor_wall) * self.speed
        return self.t

    def advanced_to(self, t: float) -> None:
        """Record that the engine has reached ``t``."""
        self.t = max(self.t, float(t))
        if self.running and self.mode == "realtime" and self.t > self.target() + 1e-9:
            self._anchor_wall, self._anchor_t = self._wall(), self.t

    def reset(self) -> None:
        self.t, self.running, self._anchor_wall, self._anchor_t = 0.0, False, None, 0.0
