from __future__ import annotations


def checkpoint(step: str, label: str, *, debug: bool, **context: object) -> None:
    print(f"[{step}] checkpoint: {label}", flush=True)
    for key, value in context.items():
        print(f"[{step}]   {key} = {value}", flush=True)
    if debug:
        breakpoint()
