from __future__ import annotations

import importlib.util
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

_HAS_PROPERTY_DEPS = all(
    importlib.util.find_spec(name) is not None
    for name in ("numpy", "trimesh", "vtkmodules")
)


@unittest.skipUnless(importlib.util.find_spec("scipy"), "requires scipy")
class QhullTests(unittest.TestCase):
    def test_qhull_builds_an_outward_solid_from_unquantized_points(self) -> None:
        import numpy as np
        import trimesh

        from sim_asset_tools.mesh.coacd import decompose_mesh

        mesh = trimesh.creation.box(extents=(0.12, 0.21, 0.31))
        mesh.apply_translation((0.513, -0.127, 0.287))
        points = np.vstack([mesh.vertices, mesh.centroid])
        stock = mock.Mock(side_effect=AssertionError("stock hull should not run"))
        sources = mock.Mock(return_value=[points])
        module = SimpleNamespace(
            Mesh=mock.Mock(), run_coacd=stock, run_coacd_source_points=sources
        )

        with mock.patch.dict(sys.modules, {"coacd": module}):
            (part,) = decompose_mesh(mesh, hull_backend="qhull", seed=None)

        self.assertTrue(part.is_volume)
        stock.assert_not_called()
        self.assertNotIn("seed", sources.call_args.kwargs)
        np.testing.assert_array_equal(
            np.unique(part.vertices, axis=0), np.unique(mesh.vertices, axis=0)
        )
        self.assertAlmostEqual(part.volume, mesh.volume)

    def test_qhull_requires_the_source_point_api(self) -> None:
        import trimesh

        from sim_asset_tools.mesh.coacd import decompose_mesh

        stock = mock.Mock()
        module = SimpleNamespace(Mesh=mock.Mock(), run_coacd=stock)
        with (
            mock.patch.dict(sys.modules, {"coacd": module}),
            self.assertRaisesRegex(RuntimeError, "run_coacd_source_points"),
        ):
            decompose_mesh(trimesh.creation.box(), hull_backend="qhull")
        stock.assert_not_called()


@unittest.skipUnless(importlib.util.find_spec("numpy"), "requires numpy")
class MeshTests(unittest.TestCase):
    def test_body_geometry_fingerprint_has_a_cross_repository_golden_value(
        self,
    ) -> None:
        import numpy as np

        from sim_asset_tools.mesh import body_geometry_sha256

        mesh = SimpleNamespace(
            vertices=np.asarray(
                [
                    [0.7148085236549377, 0.0, 0.0],
                    [0.0, 0.727572500705719, 0.0],
                    [0.0, 0.0, 0.766837477684021],
                    [
                        -0.4121514856815338,
                        -0.6345754861831665,
                        -0.10000000149011612,
                    ],
                ],
                dtype=np.float32,
            ),
            faces=np.asarray(
                [[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]],
                dtype=np.int32,
            ),
        )

        self.assertEqual(
            body_geometry_sha256([mesh]),
            "0aa8e3ec34b9e3784f29dd2103e3772a32f45ecf6eb7bc679679010864420d6b",
        )
        reordered = SimpleNamespace(
            vertices=mesh.vertices,
            faces=mesh.faces[::-1, ::-1],
        )
        self.assertNotEqual(
            body_geometry_sha256([reordered]),
            body_geometry_sha256([mesh]),
        )
        nonfinite = SimpleNamespace(
            vertices=mesh.vertices.copy(),
            faces=mesh.faces,
        )
        nonfinite.vertices[0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "finite"):
            body_geometry_sha256([nonfinite])

    def test_body_geometry_fingerprint_concatenates_meshes(self) -> None:
        import trimesh

        from sim_asset_tools.mesh import body_geometry_sha256

        left = trimesh.creation.box(extents=(0.5, 1.0, 1.0))
        right = trimesh.creation.box(extents=(0.5, 1.0, 1.0))
        left.apply_translation((-0.25, 0.0, 0.0))
        right.apply_translation((0.25, 0.0, 0.0))

        self.assertEqual(
            body_geometry_sha256([left, right]),
            body_geometry_sha256([trimesh.util.concatenate((left, right))]),
        )

    def test_validation_checks_orientation_of_every_component(self) -> None:
        import numpy as np

        from sim_asset_tools.mesh import validate_mesh

        class Mesh:
            is_watertight = True
            is_winding_consistent = True

            def __init__(self, *, reverse_second: bool) -> None:
                tetrahedron = np.array(
                    [
                        [0.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0],
                    ]
                )
                faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
                second_faces = faces[:, ::-1] if reverse_second else faces
                self.vertices = np.vstack((tetrahedron, tetrahedron + [2.0, 0.0, 0.0]))
                self.faces = np.vstack((faces, second_faces + 4))
                self.area_faces = np.ones(len(self.faces))

        self.assertEqual(validate_mesh(Mesh(reverse_second=False), watertight=True), [])
        self.assertEqual(
            validate_mesh(Mesh(reverse_second=True), watertight=True),
            ["mesh normals must face outward"],
        )

    def test_microscopic_shell_cleanup_retains_larger_inverted_shells(self) -> None:
        import trimesh

        from sim_asset_tools.mesh.validation import (
            remove_microscopic_inverted_shells,
            validate_mesh,
        )

        body = trimesh.creation.box()
        for extents in ([0.2, 0.2, 0.2], [0.1, 0.1, 1e-7]):
            with self.subTest(extents=extents):
                shell = trimesh.creation.box(extents=extents)
                shell.invert()
                shell.apply_translation((2, 0, 0))
                mesh = trimesh.util.concatenate([body, shell])
                cleaned, removed = remove_microscopic_inverted_shells(mesh)
                self.assertIs(cleaned, mesh)
                self.assertEqual(removed, 0)
                self.assertEqual(
                    validate_mesh(cleaned, watertight=True),
                    ["mesh normals must face outward"],
                )


@unittest.skipUnless(_HAS_PROPERTY_DEPS, "requires mesh property dependencies")
class MeshPropertyTests(unittest.TestCase):
    def test_collision_and_obb_properties(self) -> None:
        import numpy as np
        import trimesh

        from sim_asset_tools.mesh import collision_properties, oriented_bounding_box

        box = trimesh.creation.box(extents=[2.0, 3.0, 4.0])
        collision = collision_properties(box)
        obb = oriented_bounding_box(box)

        self.assertAlmostEqual(collision["volume"], 24.0)
        self.assertTrue(np.allclose(collision["center_of_mass"], [0, 0, 0]))
        self.assertTrue(
            np.allclose(
                collision["inertia_per_unit_mass"],
                np.diag([25.0 / 12.0, 20.0 / 12.0, 13.0 / 12.0]),
            )
        )
        self.assertTrue(
            np.allclose(
                np.asarray(obb["axes"]) @ np.asarray(obb["axes"]).T,
                np.eye(3),
            )
        )
        self.assertTrue(np.allclose(sorted(obb["extents"]), [2.0, 3.0, 4.0]))


if __name__ == "__main__":
    unittest.main()
