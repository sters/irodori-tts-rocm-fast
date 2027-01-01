"""Keeping the GPU from falling asleep between requests."""

import threading
import time

# After 0.3 seconds without work the GPU sleeps, and waking up takes it 0.1 to 0.4 seconds.
PING = 0.1

_until = 0.0
_pinger = None


def _ping():
    import torch

    one = torch.ones(1, device="cuda")
    while time.monotonic() < _until:
        # Without waiting for the result, the operation would not be sent.
        one.add_(1).item()
        time.sleep(PING)


def stay_awake(seconds=30):
    """Keeps the GPU awake for ``seconds`` from now, with something tiny to do every 0.1 s.

    For a program that stays loaded between requests: call it at each of them. 0 lets the GPU sleep.
    """
    global _until, _pinger
    _until = time.monotonic() + seconds
    if seconds > 0 and (_pinger is None or not _pinger.is_alive()):
        _pinger = threading.Thread(target=_ping, daemon=True)
        _pinger.start()
