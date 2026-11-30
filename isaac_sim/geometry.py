"""Engine-independent shirt topology and geometric diagnostics (metres, Z-up).

Torso and sleeve vertex order matches physical.backend.garment.make_tshirt_mesh.
No simulator imports; diagnostics are not task-success scores.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

Point = tuple[float, float, float]


@dataclass(frozen=True)
class ShirtMesh:
    rest: tuple[Point, ...]
    points: tuple[Point, ...]
    triangles: tuple[tuple[int, int, int], ...]
    groups: dict[str, tuple[int, ...]]
    seams: dict[str, tuple[int, ...]]


def make_shirt(center: Point, fold: dict[str, float], yaw: float = 0.0) -> ShirtMesh:
    """Create connected torso + sleeves; folds change initial pose, not rest shape."""
    if not all(math.isfinite(v) for v in (*center, yaw)):
        raise ValueError("non-finite garment pose")
    amounts = {k: float(fold.get(k, 0.0)) for k in ('leftSleeve', 'rightSleeve', 'sidePanels')}
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in amounts.values()):
        raise ValueError("initial folds must be finite values in [0, 1]")
    rest, points, faces = [], [], []
    groups, seams = {}, {}
    # Same X/Z yaw convention as the source Y-up trace, after axis exchange.
    def world(p):
        x, y, z = p
        return (center[0] + math.cos(yaw)*x + math.sin(yaw)*y,
                center[1] - math.sin(yaw)*x + math.cos(yaw)*y, center[2] + z)

    for row in range(21):
        y = -0.62 + 1.24 * row / 20
        for col in range(17):
            x = -0.42 + 0.84 * col / 16
            rest.append(world((x, y, 0.0)))
            height = 0.0
            if not 8 <= row <= 12 and (col < 4 or col > 12):
                sign = -1 if x < 0 else 1
                theta = math.pi * amounts['sidePanels']
                extent = abs(x) - 0.21
                x = sign * (0.21 + extent * math.cos(theta))
                height = extent * math.sin(theta) + (0.012 if sign < 0 else 0.024)*amounts['sidePanels']
            points.append(world((x, y, height)))
    for row in range(20):
        for col in range(16):
            a = row*17 + col
            faces.extend(((a, a+17, a+1), (a+1, a+17, a+18)))
    for side, sign, seam_col in [('left', -1, 0), ('right', 1, 16)]:
        sleeve = {}
        theta = math.pi * amounts[side+'Sleeve']
        for row in range(8, 13):
            sleeve[row, 0] = row*17 + seam_col
            y = -0.62 + 1.24*row/20
            for col in range(1, 9):
                extent = 0.50*col/8
                sleeve[row, col] = len(points)
                rest.append(world((sign*(0.42+extent), y, 0.0)))
                points.append(world((sign*(0.42+extent*math.cos(theta)), y,
                                     extent*math.sin(theta)+(0.018 if sign < 0 else 0.036)*amounts[side+'Sleeve'])))
        for row in range(8, 12):
            for col in range(8):
                a,b,c,d = sleeve[row,col],sleeve[row,col+1],sleeve[row+1,col],sleeve[row+1,col+1]
                faces.extend(((a,b,c),(b,d,c)) if side == 'left' else ((a,c,b),(b,c,d)))
        groups[side+'_cuff'] = tuple(sleeve[row,8] for row in range(8,13))
        seams[side+'_cuff'] = tuple(sleeve[row,0] for row in range(8,13))
        rows = (*range(8), *range(13,21))
        groups[side+'_panel'] = tuple(row*17+seam_col for row in rows)
        seams[side+'_panel'] = tuple(row*17+(4 if side=='left' else 12) for row in rows)
    result = ShirtMesh(tuple(rest), tuple(points), tuple(faces), groups, seams)
    for positions in (result.rest, result.points):
        for a,b,c in result.triangles:
            u = [positions[b][i]-positions[a][i] for i in range(3)]
            v = [positions[c][i]-positions[a][i] for i in range(3)]
            cross = (u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0])
            if sum(x*x for x in cross) < 1e-18:
                raise ValueError('degenerate garment triangle')
    return result


def select_patch(points, triangles, position, occupied=(), radius=0.12, count=3):
    """Select one local material patch; exclude other owners and remote nodes."""
    candidates = [i for i,p in enumerate(points) if i not in occupied and math.dist(p,position) <= radius]
    if not candidates:
        return ()
    planar = {i: math.hypot(points[i][0]-position[0], points[i][1]-position[1]) for i in candidates}
    closest = min(planar.values())
    seed = min((i for i in candidates if planar[i] <= closest+0.01),
               key=lambda i: (-points[i][2], math.dist(points[i],position)))
    neighborhood = {seed}
    for face in triangles:
        if seed in face:
            neighborhood.update(face)
    ranked = sorted((i for i in candidates if i in neighborhood),
                    key=lambda i: (i != seed, math.dist(points[i],points[seed])))
    return tuple(ranked[:count])


def select_finite_patch(points, triangles, position, occupied=(), reach=0.12,
                        patch_radius=0.075, count=3):
    """Choose a reachable center, then a finite local material patch.

    Reach applies to the center; patch size applies around that center. This
    keeps a proxy's patch from collapsing to one vertex at the reach boundary.
    This remains a finite-area grasp proxy, not a two-finger contact solver.
    """
    seed = select_patch(points, triangles, position, occupied, radius=reach, count=1)
    if not seed:
        return ()
    seed = seed[0]
    neighborhood = {seed}
    for face in triangles:
        if seed in face:
            neighborhood.update(face)
    candidates = [n for n in neighborhood if n not in occupied
                  and math.dist(points[n], points[seed]) <= patch_radius]
    ranked = sorted(candidates, key=lambda n: (n != seed, math.dist(points[n], points[seed]), n))
    # A smaller patch is a failed grasp, never silently a successful point pin.
    return tuple(ranked[:count]) if len(ranked) >= count else ()


def measure_shape(mesh: ShirtMesh, points) -> dict[str, float]:
    """Seam-relative inward progress plus height; never a success classifier."""
    if len(points) != len(mesh.points) or any(not math.isfinite(v) for p in points for v in p):
        raise ValueError('invalid simulated garment points')
    metrics = {}
    for name, nodes in mesh.groups.items():
        inward, heights = [], []
        for node,seam in zip(nodes,mesh.seams[name]):
            r = [mesh.rest[node][i]-mesh.rest[seam][i] for i in (0,1)]
            length = math.hypot(*r)
            # 0: extended outward, 1: reflected across seam, .5: vertical.
            projection = sum((points[node][i]-points[seam][i])*r[i] for i in (0,1))/(length*length)
            inward.append(max(0.0,min(1.0,(1.0-projection)/2)))
            heights.append(abs(points[node][2]-points[seam][2]))
        metrics[name+'_inward'] = sum(inward)/len(inward)
        metrics[name+'_height_m'] = sum(heights)/len(heights)
    return metrics
