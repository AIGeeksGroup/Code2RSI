"""Start Kit before importing USD/Omniverse, without forwarding application flags."""
from __future__ import annotations

import sys


def create_application(**settings):
    # Kit consumes sys.argv too. Our --scene/--trace/etc. are not Kit flags.
    argv = sys.argv
    try:
        sys.argv = argv[:1]
        from isaacsim import SimulationApp
        return SimulationApp(settings)
    finally:
        sys.argv = argv
