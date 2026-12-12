"""Геометрия форм: контур по 3D-модели, разбиение на выпуклые части, признаки."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely
import trimesh
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

MAX_SIZE = 0.12        # наибольший размер контура после масштабирования, м
SIMPLIFY_TOL = 0.0015  # допуск упрощения контура, м
MAX_VERTICES = 64
MIN_CONCAVITY_FRAC = 0.01  # вогнутость учитывается, если её площадь >= 1% площади формы

EGAD_NAME = re.compile(r"^([A-Z])(\d+)(?:_(\d+))?$")


@dataclass
class Shape:
    sid: int
    name: str
    source: str                 # egad_train / egad_eval
    egad_difficulty: int        # буква сетки (трудность захвата), 0..24
    egad_complexity: int        # число сетки (сложность), 0..25
    vertices: np.ndarray        # контур (n, 2), против часовой стрелки, центр масс в нуле
    pieces: list = field(default_factory=list)   # выпуклые части, список массивов (k, 2)
    features: dict = field(default_factory=dict)


def parse_egad_name(stem: str) -> tuple[int, int]:
    m = EGAD_NAME.match(stem)
    if not m:
        return -1, -1
    return ord(m.group(1)) - ord("A"), int(m.group(2))


def footprint(mesh: trimesh.Trimesh) -> Polygon:
    """Внешняя граница проекции модели на стол в наиболее вероятном устойчивом положении."""
    try:
        transforms, probs = trimesh.poses.compute_stable_poses(mesh, n_samples=1)
        T = transforms[int(np.argmax(probs))]
    except Exception:
        # запасной вариант: наименьшая главная ось модели вертикальна
        _, vecs = np.linalg.eigh(np.cov(mesh.vertices.T))
        T = np.eye(4)
        T[:3, :3] = vecs[:, ::-1].T
    m = mesh.copy()
    m.apply_transform(T)
    tris = m.vertices[m.faces][:, :, :2]
    e1, e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
    area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    polys = shapely.polygons(tris[area > 1e-12])
    geom = unary_union(polys)
    if isinstance(geom, MultiPolygon):
        geom = max(geom.geoms, key=lambda g: g.area)
    return Polygon(geom.exterior)


def normalize(poly: Polygon) -> Polygon:
    rect = poly.minimum_rotated_rectangle
    xy = np.asarray(rect.exterior.coords)[:4]
    sides = np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1)
    scale = MAX_SIZE / sides.max()
    poly = shapely.affinity.scale(poly, scale, scale, origin=(0, 0))
    c = poly.centroid
    poly = shapely.affinity.translate(poly, -c.x, -c.y)
    tol = SIMPLIFY_TOL
    simple = poly.simplify(tol, preserve_topology=True)
    while len(simple.exterior.coords) - 1 > MAX_VERTICES:
        tol *= 1.5
        simple = poly.simplify(tol, preserve_topology=True)
    simple = shapely.make_valid(simple)
    if isinstance(simple, (MultiPolygon, shapely.GeometryCollection)):
        simple = max((g for g in simple.geoms if isinstance(g, Polygon)), key=lambda g: g.area)
    simple = shapely.geometry.polygon.orient(Polygon(simple.exterior), 1.0)
    c = simple.centroid
    return shapely.affinity.translate(simple, -c.x, -c.y)


def _is_convex(poly: Polygon) -> bool:
    return poly.convex_hull.area - poly.area <= 1e-10 + 1e-7 * poly.area


def convex_pieces(poly: Polygon) -> list[np.ndarray]:
    """Триангуляция с ограничениями и жадное слияние треугольников (Хертель-Мельхорн)."""
    if _is_convex(poly):
        return [np.asarray(poly.exterior.coords)[:-1]]
    tris = list(shapely.constrained_delaunay_triangles(poly).geoms)
    pieces = [t for t in tris if t.area > 1e-10]
    merged = True
    while merged:
        merged = False
        for i in range(len(pieces)):
            for j in range(i + 1, len(pieces)):
                shared = pieces[i].boundary.intersection(pieces[j].boundary)
                if shared.length <= 1e-9:
                    continue
                u = unary_union([pieces[i], pieces[j]])
                if isinstance(u, Polygon) and _is_convex(u):
                    pieces[i] = shapely.geometry.polygon.orient(u.simplify(0.0), 1.0)
                    del pieces[j]
                    merged = True
                    break
            if merged:
                break
    return [np.asarray(p.exterior.coords)[:-1] for p in pieces]


def resample_contour(vertices: np.ndarray, k: int) -> np.ndarray:
    """k точек, равномерно распределённых по длине контура, начиная с вершины с наибольшим x."""
    start = int(np.argmax(vertices[:, 0]))
    v = np.roll(vertices, -start, axis=0)
    closed = np.vstack([v, v[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], k, endpoint=False)
    return np.stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])], axis=1)


def principal_frame(vertices: np.ndarray) -> np.ndarray:
    """Поворот контура к главным осям области (для модели прогноза)."""
    _, vecs = second_moments(Polygon(vertices))
    return vertices @ vecs


def second_moments(poly: Polygon) -> tuple[np.ndarray, np.ndarray]:
    """Центральные вторые моменты области (по треугольникам веера от центра масс)."""
    c = np.array(poly.centroid.coords[0])
    v = np.asarray(poly.exterior.coords)[:-1] - c
    a, b = v, np.roll(v, -1, axis=0)
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    Ixx = np.sum(cross * (a[:, 1] ** 2 + a[:, 1] * b[:, 1] + b[:, 1] ** 2)) / 12
    Iyy = np.sum(cross * (a[:, 0] ** 2 + a[:, 0] * b[:, 0] + b[:, 0] ** 2)) / 12
    Ixy = np.sum(cross * (a[:, 0] * b[:, 1] + 2 * a[:, 0] * a[:, 1] + 2 * b[:, 0] * b[:, 1] + b[:, 0] * a[:, 1])) / 24
    # ковариация точек области: Cxx = Iyy/A (интеграл x^2 dA / A)
    A = poly.area
    C = np.array([[Iyy, Ixy], [Ixy, Ixx]]) / A
    lam, vecs = np.linalg.eigh(C)
    return lam[::-1], vecs[:, ::-1]


def geometric_features(poly: Polygon, egad_complexity: int) -> dict:
    A = poly.area
    hull = poly.convex_hull
    deficit = 1.0 - A / hull.area
    lam, _ = second_moments(poly)
    elong = 1.0 - np.sqrt(max(lam[1], 0) / lam[0])
    Iz = (lam[0] + lam[1]) * A               # полярный момент при единичной плотности: интеграл r^2 dA
    inertia_ratio = 2 * np.pi * Iz / A ** 2
    diff = hull.difference(poly)
    parts = list(diff.geoms) if hasattr(diff, "geoms") else ([diff] if not diff.is_empty else [])
    n_conc = sum(1 for p in parts if p.area >= MIN_CONCAVITY_FRAC * A)
    return {
        "deficit": float(deficit),
        "elongation": float(elong),
        "n_concavities": int(n_conc),
        "inertia_ratio": float(inertia_ratio),
        "egad_complexity": int(egad_complexity),
        "area": float(A),
    }


def load_shape(path: Path, sid: int, source: str) -> Shape:
    mesh = trimesh.load(path, force="mesh", process=True)
    poly = normalize(footprint(mesh))
    diff_idx, comp_idx = parse_egad_name(path.stem)
    verts = np.asarray(poly.exterior.coords)[:-1]
    return Shape(
        sid=sid,
        name=path.stem,
        source=source,
        egad_difficulty=diff_idx,
        egad_complexity=comp_idx,
        vertices=verts,
        pieces=convex_pieces(poly),
        features=geometric_features(poly, comp_idx),
    )
