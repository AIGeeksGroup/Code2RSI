from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from framework.isolation import check, clean_env, command as sandbox_command, runtime_paths
from framework.execution import atomic_text, locked_work, safe_child

PROBE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_\-]*\.py$")
THREADS = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
PARALLEL = 4


class Probes:
    def __init__(self, config: dict, work: Path):
        physics = config.get("physics", {})
        self.work = work
        self.dir = safe_child(work, "probes")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.timeout = int(physics.get("timeout_sec", 300))
        self.runner = physics.get("runner", "sif")
        self.python = config["paths"].get("python") or "python3"
        self.runtime_ro = physics.get("runtime_ro", [])
        if self.runner == "sif":
            repo = Path(config["paths"]["benchmark_repo"])
            runtime = tomllib.loads((repo / config["paths"].get(
                "runtime_template", ".local/runtime.template.toml")).read_text(encoding="utf-8"))
            self.apptainer = runtime["sif"]["executable"]
            self.image = str(repo / runtime["agent"]["image"]["sif"])

    def files(self) -> dict[str, str]:
        return {p.name: p.read_text(encoding="utf-8") for p in sorted(self.dir.glob("*.py"))}

    def probes(self) -> list[Path]:
        return [p for p in sorted(self.dir.glob("*.py")) if not p.name.startswith("_")]

    @locked_work
    def apply(self, reply: dict) -> None:
        for name in [item['path'] for item in reply.get('probes', [])] + reply.get('delete', []):
            if not PROBE_NAME.fullmatch(name):
                raise ValueError('Probe paths must be flat Python filenames')
            safe_child(self.dir, name)
        for item in reply.get("probes", []):
            atomic_text(safe_child(self.dir, item['path']), item['content'])
        for name in reply.get("delete", []):
            safe_child(self.dir, name).unlink(missing_ok=True)

    def command(self, probe: Path, world: Path) -> list[str]:
        if self.runner == "host":
            import shutil
            check()
            executable = Path(shutil.which(self.python) or self.python).absolute()
            roots = [*self.runtime_ro]
            if executable == Path(sys.executable).absolute():
                roots += [sys.prefix, sys.base_prefix]
            runtime = runtime_paths([executable.resolve(), *roots], private=[self.dir.parent])
            return sandbox_command([str(executable), str(probe.resolve()), str(world.resolve())],
                                   self.dir.resolve(), readonly=[*runtime, self.dir.resolve(), world.resolve()])
        return [self.apptainer, "exec", "--containall", "--cleanenv", "--pwd", "/probe",
                "--no-home", "--no-mount", "hostfs,cwd,home,bind-paths", "--no-eval",
                "--net", "--network", "none",
                *(item for name, value in THREADS.items() for item in ("--env", f"{name}={value}")),
                "-B", f"{self.dir.resolve()}:/probe:ro", "-B", f"{world.resolve()}:/world:ro",
                self.image, "python3", f"/probe/{probe.name}", "/world"]

    def run_one(self, probe: Path, world: Path) -> dict:
        try:
            done = subprocess.run(self.command(probe, world), capture_output=True, text=True,
                                  timeout=self.timeout, cwd=self.dir, env=clean_env() | THREADS)
        except subprocess.TimeoutExpired:
            return {"error": f"timed out after {self.timeout} s"}
        text = done.stdout.strip()
        try:
            report = json.loads(text[text.find("{"):text.rfind("}") + 1])
            if done.returncode == 0 and isinstance(report.get("checks"), list):
                return report
        except ValueError:
            pass
        return {"error": f"exit {done.returncode}: {(done.stderr or done.stdout)[-800:]}"}

    @locked_work
    def run(self, worlds: list[tuple[str, Path]]) -> dict[str, dict[str, dict]]:

        jobs = [(label, world, probe) for label, world in worlds for probe in self.probes()]
        with ThreadPoolExecutor(max_workers=PARALLEL) as pool:
            reports = list(pool.map(lambda job: self.run_one(job[2], job[1]), jobs))
        results: dict[str, dict[str, dict]] = {label: {} for label, _ in worlds}
        for (label, _, probe), report in zip(jobs, reports):
            results[label][probe.stem] = report
        return results


def inventory(world: Path) -> str:

    lines = [f"files: {sorted(p.name for p in world.iterdir())}"]
    for path in sorted((world / "dynamics").glob("*.npz"))[:12]:
        with np.load(path) as data:
            lines.append(f"dynamics/{path.name}: " + ", ".join(f"{k} {data[k].shape} {data[k].dtype}" for k in data.files))
    meshes = sorted((world / "meshes").glob("*.npz"))
    if meshes:
        with np.load(meshes[0]) as data:
            keys = data.files
        lines.append(f"meshes/: {len(meshes)} files, e.g. {meshes[0].name} with {len(keys)} arrays ({keys[:2]} …)")
    return "\n".join(lines)


def pass_rate(results: dict[str, dict[str, dict]]) -> float | None:
    checks = [c.get("ok") is True for probes in results.values() for r in probes.values()
              for c in r.get("checks", [])]
    return round(sum(checks) / len(checks), 3) if checks else None


def summarize(results: dict[str, dict[str, dict]], limit: int) -> str:

    lines = []
    for label, probes in results.items():
        lines.append(f"## {label}")
        for name, report in probes.items():
            if "error" in report:
                lines.append(f"- {name}: ERROR {' '.join(report['error'].split())[:300]}")
                continue
            checks = report["checks"]
            failed = [c for c in checks if c.get("ok") is not True]
            lines.append(f"- {name}: {len(checks) - len(failed)}/{len(checks)} ok")
            for c in failed:
                lines.append(f"  - FAIL {c.get('name')}: value={c.get('value')} {str(c.get('detail', ''))[:200]}")
    text = "\n".join(lines) or "(no probe results)"
    return text if len(text) <= limit else text[:limit] + "\n… truncated …"
