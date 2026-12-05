import argparse, json, math
from pathlib import Path

TASKS = ["pick_and_place", "manipulation_rearrangement", "push", "pull", "packing", "assembly", "open_drawer"]
DIST_TASKS = {"pick_and_place", "manipulation_rearrangement", "push", "pull"}


def closeness(err, scale=0.5):
    return max(0.0, 1.0 - float(err) / scale)


def rescore(task, res, tol, paddle_tol):
    if not res:
        return False, 0.0
    success = bool(res.get("success"))
    if task in ("pick_and_place", "manipulation_rearrangement"):
        placed = [x["placed"] and x["goal_error_xy"] < tol for x in res["placements"]]
        success = success and all(placed)
        parts = [1.0 if ok else closeness(x["goal_error_xy"]) for ok, x in zip(placed, res["placements"])]
        p = sum(parts) / len(parts)
    elif task == "push":
        returned = bool(res["paddle_returned"])
        if paddle_tol is not None and "paddle_start" in res:
            d = math.dist(res["paddle_final"][:2], res["paddle_start"][:2])
            returned = returned and d < paddle_tol
        success = success and res["goal_error_xy"] < tol and returned
        p = 0.5 * closeness(res["goal_error_xy"]) + 0.5 * (1.0 if returned else 0.0)
    elif task == "pull":
        success = success and res["goal_error_xy"] < tol
        p = closeness(res["goal_error_xy"])
    elif task == "packing":
        p = sum(1.0 for x in res["placements"] if x["inside"]) / len(res["placements"])
    elif task == "assembly":
        c = res["beam_contacts_both_pillars"]
        p = sum(1.0 for x in c if x) / len(c) if c else 0.0
    elif task == "open_drawer":
        p = min(1.0, max(0.0, res["drawer_opening_m"]) / 0.2)
    else:
        raise ValueError(task)
    if success:
        return True, 1.0
    if res.get("remaining_grasp_constraints"):
        p *= 0.9
    return False, round(min(p, 0.99), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--paddle-tol", type=float, default=None)
    ap.add_argument("--substitute", action="append", default=[], help="run:task=other_run")
    ap.add_argument("--tasks", default=None, help="comma-separated task folder names (default: the seven eval tasks); "
                    "a name is scored by its family, read from the folder's task.json or by stripping _a/_b (ext tasks)")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    root = Path(a.root)
    global TASKS
    if a.tasks:
        TASKS = [t.strip() for t in a.tasks.split(",") if t.strip()]
    subs = {}
    for s in a.substitute:
        lhs, other = s.split("=")
        run, task = lhs.split(":")
        subs[(run, task)] = other
    out_dir = root / "_metrics_uniform"
    out_dir.mkdir(exist_ok=True)
    rows = []
    for run in a.runs:
        per = {}
        for t in TASKS:
            src = root / subs.get((run, t), run) / t / "result.json"
            res = json.load(open(src)) if src.exists() else None
            if not (src.parent / "generation.json").exists():
                per[t] = dict(success=None, progress=None, source=str(src), goal_error_xy=None)
                continue
            spec_path = src.with_name("task.json")
            fam = json.load(open(spec_path)).get("family") if spec_path.exists() else None
            ok, g = rescore(fam or t.removesuffix("_a").removesuffix("_b"), res, a.tol, a.paddle_tol)
            per[t] = dict(success=ok, progress=g, source=str(src), goal_error_xy=(res or {}).get("goal_error_xy"))
        scored = [t for t in TASKS if per[t]["progress"] is not None]
        tc = sum(1 for t in scored if per[t]["success"]) / max(1, len(scored))
        pr = sum(per[t]["progress"] for t in scored) / max(1, len(scored))
        summary = dict(run=run, tolerance=a.tol, paddle_tol=a.paddle_tol, tasks=per, TC=round(tc, 4), progress=round(pr, 4),
                       scored_tasks=len(scored), expected_tasks=len(TASKS))
        json.dump(summary, open(out_dir / f"{run}.json", "w"), indent=2)
        rows.append((run, tc, pr, [per[t]["progress"] for t in TASKS]))
    fmt = lambda g: "--" if g is None else "1" if g == 1.0 else ("0" if g == 0 else f"{g:.2f}")
    lines = [f"tolerance = {a.tol} m (paddle_tol = {a.paddle_tol})", "",
             "| run | TC | Progress | " + " | ".join(TASKS) + " |", "|---" * (3 + len(TASKS)) + "|"]
    for run, tc, pr, gs in rows:
        lines.append(f"| {run} | {tc:.3f} | {pr:.3f} | " + " | ".join(fmt(g) for g in gs) + " |")
    text = "\n".join(lines)
    (out_dir / ("table.md" if not a.tasks else "table-" + a.runs[0].split("-")[-1] + ".md")).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
