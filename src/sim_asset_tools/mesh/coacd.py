"""CoACD raw-mesh processing."""

from __future__ import annotations

from typing import Any


def _part_to_mesh(part: Any):
    import trimesh

    if isinstance(part, trimesh.Trimesh):
        return part
    if hasattr(part, "vertices") and hasattr(part, "faces"):
        return trimesh.Trimesh(vertices=part.vertices, faces=part.faces, process=False)
    if isinstance(part, (tuple, list)) and len(part) == 2:
        return trimesh.Trimesh(vertices=part[0], faces=part[1], process=False)
    raise TypeError(f"Unsupported CoACD part type: {type(part)!r}")


def _decompose_with_qhull(mesh, **kwargs) -> list:
    import coacd
    import numpy as np
    import trimesh

    try:
        from scipy.spatial import ConvexHull, QhullError
    except ImportError as exc:
        raise RuntimeError("The Qhull backend requires sim-asset-tools[qhull]") from exc

    source_points = getattr(coacd, "run_coacd_source_points", None)
    if source_points is None:
        raise RuntimeError(
            "The Qhull backend requires the JYChen18/CoACD fork with "
            "run_coacd_source_points"
        )

    parts = []
    for index, points in enumerate(source_points(mesh, **kwargs)):
        try:
            hull = ConvexHull(points)
        except QhullError as exc:
            raise ValueError(f"Qhull failed for CoACD part {index}: {exc}") from exc
        faces = hull.simplices.copy()
        a, b, c = points[faces].transpose(1, 0, 2)
        # Qhull supplies outward plane normals independently of simplex winding.
        flipped = np.einsum("ij,ij->i", np.cross(b - a, c - a), hull.equations[:, :3]) < 0
        faces[flipped] = faces[flipped][:, [0, 2, 1]]
        vertex_indices = np.empty(len(points), dtype=np.intp)
        vertex_indices[hull.vertices] = np.arange(len(hull.vertices))
        part = trimesh.Trimesh(
            vertices=points[hull.vertices], faces=vertex_indices[faces], process=False
        )
        if not part.is_volume:
            raise ValueError(f"Qhull produced an invalid solid for CoACD part {index}")
        parts.append(part)
    return parts


def decompose_mesh(
    mesh,
    *,
    threshold: float = 0.05,
    max_convex_hull: int = -1,
    preprocess_mode: str = "auto",
    preprocess_resolution: int = 50,
    real_metric: bool = False,
    seed: int | None = 0,
    hull_backend: str = "coacd",
) -> list:
    """Decompose a triangle mesh and construct each final hull with the selected backend."""
    import coacd
    import numpy as np

    if hull_backend not in ("coacd", "qhull"):
        raise ValueError(f"Unsupported hull backend: {hull_backend!r}")

    coacd_mesh = coacd.Mesh(
        np.asarray(mesh.vertices, dtype=np.float64),
        np.asarray(mesh.faces, dtype=np.int32),
    )
    kwargs: dict[str, object] = {
        "threshold": threshold,
        "max_convex_hull": max_convex_hull,
        "preprocess_mode": preprocess_mode,
        "preprocess_resolution": preprocess_resolution,
        "real_metric": real_metric,
    }
    if seed is not None:
        kwargs["seed"] = seed
    if hull_backend == "qhull":
        return _decompose_with_qhull(coacd_mesh, **kwargs)
    return [_part_to_mesh(part) for part in coacd.run_coacd(coacd_mesh, **kwargs)]
