from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import re

from common import ARTIFACTS, read_json
from configuration import task_goal

REGION = (-32, 62, -32, 32, 80, 32)
BLOCK = re.compile(r"(?:minecraft:)?[a-z0-9_]+(?:\[[^\]\s]+\])?$")
AIR = {"air", "cave_air", "void_air"}
FLOORS = {"dirt", "coarse_dirt", "rooted_dirt", "podzol", "mycelium", "stone", "smooth_stone",
          "sand", "red_sand", "gravel", "cobblestone", "mossy_cobblestone", "bedrock",
          "granite", "diorite", "andesite", "polished_granite", "polished_diorite", "polished_andesite",
          "deepslate", "cobbled_deepslate", "polished_deepslate", "tuff", "calcite", "basalt",
          "polished_basalt", "smooth_basalt", "blackstone", "polished_blackstone", "obsidian",
          "crying_obsidian", "netherrack", "end_stone", "bricks", "terracotta", "glass", "ice",
          "sandstone", "prismarine", "dark_prismarine"}
FLOOR_SUFFIXES = ("_block", "_planks", "_log", "_wood", "_stem", "_hyphae", "_wool",
                  "_concrete", "_terracotta", "_ore", "_bricks", "_glass", "_sandstone", "_ice")
UNSAFE_FLOORS = {"magma_block", "honey_block"}
DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def block_id(token):
    return token.split("[", 1)[0].removeprefix("minecraft:")


def coordinate(values):
    if len(values) != 3 or any(not re.fullmatch(r"-?\d+", v) for v in values):
        raise ValueError("absolute integer coordinates required")
    point = tuple(map(int, values))
    if not all(REGION[i] <= point[i] <= REGION[i + 3] for i in range(3)):
        raise ValueError("coordinates outside supported region")
    return point


def parse_world(source: str, *, with_containers=False):
    blocks, containers, inventory, errors = {}, {}, Counter(), []
    spawn, operations = None, 0
    for number, raw in enumerate(source.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        try:
            head = parts[0]
            if head in {"setblock", "fill"}:
                nbt = None
                if head == "setblock" and "{" in line:
                    plain, nbt = line.split("{", 1)
                    parts = plain.split()
                    nbt = "{" + nbt
                size = 5 if head == "setblock" else 8
                if len(parts) not in (size, size + 1) or (len(parts) > size and parts[-1] != "replace"):
                    raise ValueError("only setblock/fill with default or replace mode is supported")
                lo = coordinate(parts[1:4])
                hi = coordinate(parts[4:7]) if head == "fill" else lo
                token = parts[size - 1]
                if not BLOCK.fullmatch(token):
                    raise ValueError("unsupported block syntax")
                block = block_id(token)
                axes = [range(min(a, b), max(a, b) + 1) for a, b in zip(lo, hi)]
                volume = math.prod(map(len, axes))
                operations += volume
                if volume > 32768 or operations > 500000:
                    raise ValueError("fill volume or total placement budget exceeded")
                items = Counter()
                if nbt is not None:
                    if block not in {"chest", "barrel"}:
                        raise ValueError("only chest/barrel Items NBT is supported")
                    match = re.fullmatch(r'\{Items:\[(.*)\]\}', re.sub(r'\s+', '', nbt))
                    if not match:
                        raise ValueError("unsupported container NBT")
                    entries = re.findall(r'\{([^{}]+)\}', match[1])
                    if not entries or re.sub(r'\{[^{}]+\}|,', '', match[1]):
                        raise ValueError("malformed Items list")
                    slots = set()
                    for entry in entries:
                        fields = dict(part.split(":", 1) for part in entry.split(","))
                        if set(fields) != {"id", "Count", "Slot"}:
                            raise ValueError("Items require exactly id, Count, Slot")
                        item = fields["id"].strip('"\'').removeprefix("minecraft:")
                        count = int(fields["Count"].removesuffix("b"))
                        slot = int(fields["Slot"].removesuffix("b"))
                        if not re.fullmatch(r"[a-z0-9_]+", item) or not 1 <= count <= 64 or not 0 <= slot <= 26 or slot in slots:
                            raise ValueError("invalid item, count or duplicate slot")
                        slots.add(slot)
                        items[item] += count
                for x in axes[0]:
                    for y in axes[1]:
                        for z in axes[2]:
                            point = (x, y, z)
                            blocks[point] = block
                            containers.pop(point, None)
                if nbt is not None:
                    containers[lo] = items
            elif head == "give":
                if len(parts) not in (3, 4) or parts[1] != "@p" or not re.fullmatch(r"(?:minecraft:)?[a-z0-9_]+", parts[2]):
                    raise ValueError("expected give @p item [count]")
                count = int(parts[3]) if len(parts) == 4 else 1
                if not 1 <= count <= 2304:
                    raise ValueError("invalid give quantity")
                inventory[block_id(parts[2])] += count
            elif head == "clear":
                if parts != ["clear", "@p"]:
                    raise ValueError("only clear @p supported")
                inventory.clear()
            elif head == "tp":
                if len(parts) not in (5, 7) or parts[1] != "@p":
                    raise ValueError("expected tp @p x y z [yaw pitch]")
                spawn = coordinate(parts[2:5])
                if len(parts) == 7 and not all(math.isfinite(float(v)) for v in parts[5:]):
                    raise ValueError("nonfinite orientation")
            elif head == "setworldspawn":
                if len(parts) != 4:
                    raise ValueError("expected setworldspawn x y z")
                point = coordinate(parts[1:])
                if spawn is None:
                    spawn = point
            elif head == "gamerule":
                if len(parts) != 3 or parts[1] not in {"doDaylightCycle", "doWeatherCycle", "sendCommandFeedback", "doMobSpawning"} or parts[2] not in {"true", "false"}:
                    raise ValueError("unsupported gamerule")
            elif head == "weather" and parts == ["weather", "clear"]:
                pass
            elif head == "time" and len(parts) == 3 and parts[1] == "set" and parts[2] in {"noon", "day", "night", "6000", "1000"}:
                pass
            elif head == "forceload" and parts == ["forceload", "add", "-32", "-32", "32", "32"]:
                pass
            elif head == "effect" and re.fullmatch(r"effect give @p minecraft:night_vision \d+ \d+ true", line):
                pass
            else:
                raise ValueError(f"unsupported command {head}")
        except (ValueError, IndexError) as exc:
            errors.append(f"line {number}: {exc}")
            if operations > 500000:
                break
    supplies = inventory.copy()
    for contents in containers.values():
        supplies.update(contents)
    result = (blocks, inventory, supplies, spawn, errors)
    return (*result, containers) if with_containers else result


def reachable_positions(blocks, spawn):
    def air(point):
        return blocks.get(point, "air") in AIR

    def standing(point):
        horizontal, height, depth = point
        floor = blocks.get((horizontal, height - 1, depth), "air")
        return (all(REGION[index] <= point[index] <= REGION[index + 3] for index in range(3))
                and air(point) and air((horizontal, height + 1, depth))
                and floor not in UNSAFE_FLOORS and (floor in FLOORS or floor.endswith(FLOOR_SUFFIXES)))

    if spawn is None or not standing(spawn):
        return set()
    reached, pending = {spawn}, [spawn]
    for horizontal, height, depth in pending:
        for offset_x, offset_z in DIRECTIONS:
            for rise in (0, 1, -1):
                point = (horizontal + offset_x, height + rise, depth + offset_z)
                head = max(height, point[1]) + 1
                if (point not in reached and standing(point)
                        and air((horizontal, head, depth)) and air((point[0], head, point[2]))):
                    reached.add(point)
                    pending.append(point)
    return reached


def evaluate_static(case: dict, folder: Path) -> dict:
    goal = task_goal(case)
    checks = []

    def check(name, ok, detail):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    texts = {}
    for name in ARTIFACTS:
        p = folder / name
        valid = p.is_file() and not p.is_symlink() and p.stat().st_size <= 200000
        if valid:
            try:
                texts[name] = p.read_text(encoding="utf-8")
            except UnicodeError:
                valid = False
        check("artifact." + name, valid and bool(texts.get(name, "").strip()),
              "Required regular UTF-8 file, nonempty, at most 200k bytes")
    try:
        task = json.loads(texts.get("task.json", ""))
        metadata_ok = isinstance(task, dict) and isinstance(task.get("instruction"), str) and bool(task["instruction"].strip())
        metadata_ok = metadata_ok and task.get("task_type") == case["task_type"]
    except (ValueError, TypeError):
        task, metadata_ok = {}, False
    check("task.metadata", metadata_ok, "Nonempty instruction and matching task_type required")
    blocks, inventory, supplies, spawn, errors, containers = parse_world(
        texts.get("scene.mcfunction", "") + "\n" + texts.get("addtask.mcfunction", ""), with_containers=True)
    check("commands.supported", not errors, "\n".join(errors[:30]) or "Supported static command subset")
    reached = reachable_positions(blocks, spawn)
    check("spawn.clear", bool(reached), "Spawn needs air at feet/head over a supported solid floor")

    def approaches(point):
        horizontal, height, depth = point
        return [(horizontal + offset_x, height + rise, depth + offset_z)
                for offset_x, offset_z in DIRECTIONS for rise in (-1, 0, 1)
                if (horizontal + offset_x, height + rise, depth + offset_z) in reached]

    available = inventory.copy()
    for point, contents in containers.items():
        above = (point[0], point[1] + 1, point[2])
        if approaches(point) and (blocks[point] != "chest" or blocks.get(above, "air") in AIR):
            available.update(contents)
    counts = Counter(blocks.values())
    rubric = case["rubric"]
    for name, count in rubric["blocks"].items():
        check("block." + name, counts[name] >= count, f"need {count}, found {counts[name]}")
    for name, count in rubric.get("items", {}).items():
        check("supply." + name, available[name] >= count, f"need {count}, found {available[name]} in inventory/reachable containers")
    for name, count in rubric.get("starting_inventory", {}).items():
        check("inventory." + name, inventory[name] >= count, f"need {count}, found {inventory[name]} after initialization")
    forbidden = set(rubric.get("forbidden_initial_items", []))
    if goal["task_type"] not in {"navigate", "obtain"}:
        forbidden.add(goal["item"])
    for name in sorted(forbidden):
        check("goal_not_precompleted." + name, supplies[name] == 0, f"final product initially supplied {supplies[name]} times")
    if goal["task_type"] == "obtain":
        check("goal_not_precompleted." + goal["item"], inventory[goal["item"]] == 0,
              "The requested item must be acquired after initialization")
        check("reachability.goal", available[goal["item"]] >= goal["count"], "Enough goal items must be reachable")
    if goal["task_type"] == "chop":
        accessible = sum(block == goal["block"] and bool(approaches(point)) for point, block in blocks.items())
        check("reachability.goal", accessible >= goal["count"], "Enough requested blocks need reachable adjacent positions")
    workstation = {"smelt": "furnace", "craft": "crafting_table", "craft_use": "crafting_table"}.get(goal["task_type"])
    if workstation:
        check("reachability.workstation", any(block == workstation and approaches(point) for point, block in blocks.items()),
              f"A {workstation} needs a reachable adjacent position")
    targets = task.get("targets") if isinstance(task, dict) else None
    if case["task_type"] == "navigate":
        expected = rubric["target_blocks"]
        valid = isinstance(targets, list) and len(targets) == len(expected)
        if valid:
            try:
                points = [coordinate([str(t[k]) for k in ("x", "y", "z")]) for t in targets]
                valid = (len(set(points)) == len(points)
                         and all(blocks.get(p) == b for p, b in zip(points, expected)))
                if spawn:
                    valid = valid and all(math.hypot(p[0]-spawn[0], p[2]-spawn[2]) >= rubric.get("target_min_distance", 0) for p in points)
                valid = valid and all(any(math.hypot(foot[0] - point[0], foot[2] - point[2]) <= goal["arrival_radius"]
                                          for foot in approaches(point)) for point in points)
            except (ValueError, KeyError, TypeError):
                valid = False
        check("navigation.targets", valid, "Ordered distinct targets must match blocks, minimum distance and reachable arrival positions")
    gate = all(c["ok"] for c in checks if c["name"].startswith(
        ("artifact.", "supply.", "inventory.", "goal_not_precompleted.", "reachability.", "navigation."))
        or c["name"] in {"task.metadata", "commands.supported", "spawn.clear"})
    score = 100.0 * sum(c["ok"] for c in checks) / len(checks) if gate else 0.0
    return {"score": score, "metric": "static_construction", "checks": checks,
            "all_checks_pass": all(c["ok"] for c in checks),
            "task_completed": None, "execution_ok": None}


def validate_external(result):
    if not isinstance(result, dict):
        raise ValueError("external evaluation must return an object")
    score = result.get("score")
    if type(score) not in (float, int) or not math.isfinite(score) or not 0 <= score <= 100:
        raise ValueError("external score must be finite and in [0,100]")
    if not isinstance(result.get("metric"), str) or not result["metric"]:
        raise ValueError("external evaluator must name its metric")
    if any(type(result.get(k)) is not bool for k in ("task_completed", "execution_ok")):
        raise ValueError("external evaluator must report boolean execution_ok and task_completed")
    if result["task_completed"] and not result["execution_ok"]:
        raise ValueError("task completion cannot coexist with failed execution")
    if not isinstance(result.get("checks"), list) or not result["checks"]:
        raise ValueError("external evaluation needs nonempty checks")
    for item in result["checks"]:
        if not isinstance(item, dict) or type(item.get("ok")) is not bool or not isinstance(item.get("name"), str):
            raise ValueError("invalid external check")
    if "all_checks_pass" in result:
        if type(result["all_checks_pass"]) is not bool:
            raise ValueError("all_checks_pass must be boolean")
        if result["all_checks_pass"] and not all(c["ok"] for c in result["checks"]):
            raise ValueError("all_checks_pass contradicts the reported checks")
    return result
