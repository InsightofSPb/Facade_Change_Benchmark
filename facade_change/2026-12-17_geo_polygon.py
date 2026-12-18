"""Planar closed-set intersection for the local GEO-001 polygon profile.

Use integer OSM coordinates for predicates. Keep the supplied GeoJSON intact
for the registry. Rings and polygon components must have disjoint boundaries.
"""
from __future__ import annotations

from itertools import combinations

SCALE = 10_000_000
RULE = "nonempty_closed_footprint_intersection_lon_lat_e7_v1"


def _point(position):
    if not isinstance(position, list) or len(position) != 2:
        raise ValueError("Expected exactly [longitude, latitude]")
    result = []
    for value, limit in zip(position, (180, 90)):
        if type(value) not in (int, float) or not -limit <= value <= limit:
            raise ValueError("Invalid WGS84 longitude or latitude")
        scaled = round(value * SCALE)
        if scaled / SCALE != value:
            raise ValueError("Coordinates must lie on the 1e-7 degree OSM grid")
        result.append(scaled)
    return tuple(result)


def _turn(a, b, c):
    return ((b[0] - a[0]) * (c[1] - a[1])
            - (b[1] - a[1]) * (c[0] - a[0]))


def _intersect(a, b, c, d):
    # The interval test is also necessary for collinear disjoint segments.
    for i in (0, 1):
        if (max(a[i], b[i]) < min(c[i], d[i])
                or max(c[i], d[i]) < min(a[i], b[i])):
            return False
    return (_turn(a, b, c) * _turn(a, b, d) <= 0
            and _turn(c, d, a) * _turn(c, d, b) <= 0)


def _edges(ring):
    return zip(ring, ring[1:])


def _ring(positions):
    if not isinstance(positions, list) or len(positions) < 4:
        raise ValueError("Expected a closed linear ring of at least four positions")
    ring = [_point(p) for p in positions]
    if ring[0] != ring[-1] or len(set(ring[:-1])) != len(ring) - 1:
        raise ValueError("Open ring or repeated vertex")
    if max(x for x, y in ring) - min(x for x, y in ring) >= 180 * SCALE:
        raise ValueError("Only local rings without antimeridian wrapping are supported")

    # Adjacent edges may share only their common vertex. For non-neighbours
    # even a single contact invalidates a simple ring.
    edges = list(_edges(ring))
    for i, (a, b) in enumerate(edges):
        p = edges[i - 1][0]
        if _turn(p, a, b) == 0 and sum((p[j] - a[j]) * (b[j] - a[j])
                                       for j in (0, 1)) > 0:
            raise ValueError("Ring doubles back on itself")
        for j in range(i + 2, len(edges)):
            if i == 0 and j == len(edges) - 1:
                continue
            if _intersect(a, b, *edges[j]):
                raise ValueError("Self-intersecting ring")
    return ring


def _inside(point, ring):
    """Odd ray crossings. Call only after ruling out boundary contact."""
    odd = False
    for a, b in _edges(ring):
        if (a[1] > point[1]) != (b[1] > point[1]):
            if (_turn(a, b, point) > 0) == (b[1] > a[1]):
                odd = not odd
    return odd


def _boundaries_meet(first, second):
    return any(_intersect(a, b, c, d) for a, b in _edges(first)
               for c, d in _edges(second))


def _polygon(coordinates):
    if not isinstance(coordinates, list) or not coordinates:
        raise ValueError("Empty or malformed Polygon")
    rings = [_ring(r) for r in coordinates]
    shell, *holes = rings
    for outer, inner in combinations(rings, 2):
        if _boundaries_meet(outer, inner):
            raise ValueError("Polygon rings touch or cross")
    if not all(_inside(h[0], shell) for h in holes):
        raise ValueError("Hole outside shell")
    for a, b in combinations(holes, 2):
        if _inside(a[0], b) or _inside(b[0], a):
            raise ValueError("Nested holes")
    return rings


def _contains(polygon, point):
    return (_inside(point, polygon[0])
            and not any(_inside(point, h) for h in polygon[1:]))


def intersects(first, second):
    """With disjoint boundaries only containment can yield an intersection."""
    return (any(_boundaries_meet(a, b) for a in first for b in second)
            or _contains(first, second[0][0]) or _contains(second, first[0][0]))


def polygons(geometry, *, study_area=False):
    if not isinstance(geometry, dict) or set(geometry) != {"type", "coordinates"}:
        raise ValueError("Expected a GeoJSON geometry with type and coordinates")
    coordinates = geometry["coordinates"]
    if geometry["type"] == "Polygon":
        return [_polygon(coordinates)]
    if study_area or geometry["type"] != "MultiPolygon":
        raise ValueError("Expected Polygon (also MultiPolygon for OSM features)")
    if not isinstance(coordinates, list) or not coordinates:
        raise ValueError("Empty or malformed MultiPolygon")
    parts = [_polygon(c) for c in coordinates]
    if any(intersects(a, b) for a, b in combinations(parts, 2)):
        raise ValueError("MultiPolygon components touch or overlap")
    return parts
