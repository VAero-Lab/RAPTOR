"""
raptor_service — RAPTOR as a live operations engine (Product 5).

A separate package from ``raptor`` (install with the ``service`` extra:
``pip install -e .[service]``). The engine (``engine``), clock, traffic
model, order generator and synthetic inputs need numpy/scipy and
the ``raptor`` core; ``schemas`` and ``engine`` need pydantic; ``app``
needs FastAPI.
Nothing here imports Omniverse (``omni``/``pxr``): viewers are clients
of the HTTP/WebSocket API.

    python -m scripts.run_service                 # serve on :8765
    python -m scripts.run_emulation_validation    # headless validation
"""

__version__ = "0.1.0"
