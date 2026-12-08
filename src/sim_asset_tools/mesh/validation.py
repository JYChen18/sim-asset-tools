"""Mesh validation shared by raw-mesh operations and prepared assets."""

from __future__ import annotations


def _component_geometry(vertices, faces, np):
    """Index faces by vertex-connected component, with signed local volumes."""
    parents = list(range(len(vertices)))

    def find(vertex: int) -> int:
        while parents[vertex] != vertex:
            parents[vertex] = parents[parents[vertex]]
            vertex = parents[vertex]
        return vertex

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    for first, second, third in faces:
        union(int(first), int(second))
        union(int(first), int(third))

    roots = [find(int(face[0])) for face in faces]
    _, first_faces, labels = np.unique(roots, return_index=True, return_inverse=True)
    first_vertices = vertices[faces[first_faces, 0]]
    # Integrating in component-local coordinates avoids cancellation on tiny
    # shells when the prepared mesh retains an offset source origin.
    a, b, c = (vertices[faces] - first_vertices[labels, None]).transpose(1, 0, 2)
    signed_face_volumes = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
    volumes = np.bincount(labels, weights=signed_face_volumes, minlength=len(first_faces))
    return labels, volumes


def remove_microscopic_inverted_shells(mesh):
    """Remove disconnected inverted shells that are small in volume and extent."""
    import numpy as np

    if validate_mesh(mesh) or not mesh.is_watertight or not mesh.is_winding_consistent:
        return mesh, 0

    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    labels, volumes = _component_geometry(vertices, faces, np)
    largest = int(volumes.argmax())
    reference_volume = volumes[largest]
    if reference_volume <= 0:
        return mesh, 0

    candidates = np.flatnonzero((volumes < 0) & (volumes >= -1e-8 * reference_volume))
    if not len(candidates):
        return mesh, 0

    reference_extent = np.ptp(vertices[faces[labels == largest]], axis=(0, 1)).max()
    keep = np.ones(len(volumes), dtype=bool)
    for label in candidates:
        extent = np.ptp(vertices[faces[labels == label]], axis=(0, 1)).max()
        # A spatially large thin sheet can have a small signed volume.
        if extent <= 0.005 * reference_extent:
            keep[label] = False

    removed_count = int(np.count_nonzero(~keep))
    if not removed_count:
        return mesh, 0

    cleaned = mesh.copy()
    cleaned.update_faces(keep[labels])
    cleaned.remove_unreferenced_vertices()
    return cleaned, removed_count


def validate_mesh(mesh, *, watertight: bool = False) -> list[str]:
    """Return structural and optional closed-surface validation errors."""
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "Mesh validation requires numpy from sim-asset-tools"
        ) from exc

    errors: list[str] = []
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    if vertices.ndim != 2 or vertices.shape[1:] != (3,):
        errors.append("mesh vertices must have shape (n, 3)")
    if faces.ndim != 2 or faces.shape[1:] != (3,):
        errors.append("mesh faces must have shape (n, 3)")
    if vertices.size == 0 or faces.size == 0:
        errors.append("mesh must contain at least one triangle")
    if vertices.size and not np.isfinite(vertices).all():
        errors.append("mesh vertices must be finite")
    if faces.size and (faces.min() < 0 or faces.max() >= len(vertices)):
        errors.append("mesh faces reference invalid vertices")
    if (
        faces.size
        and len(getattr(mesh, "area_faces", ()))
        and bool(np.any(mesh.area_faces <= 1.0e-20))
    ):
        errors.append("mesh must not contain degenerate faces")
    if watertight and not errors:
        if not mesh.is_watertight:
            errors.append("mesh must be watertight")
        elif not mesh.is_winding_consistent:
            errors.append("mesh winding must be consistent")
        elif np.any(_component_geometry(vertices, faces, np)[1] <= 0):
            errors.append("mesh normals must face outward")
    return errors
