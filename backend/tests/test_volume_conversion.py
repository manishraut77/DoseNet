from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from backend.services import volume_conversion


class CsvToDenseVolumeTests(unittest.TestCase):
    def test_parses_flat_sparse_csv(self) -> None:
        csv_text = ",data\n0,11\n1,22\n5,33\n"
        shape = (2, 2, 2)
        dense = volume_conversion.csv_bytes_to_dense_volume(csv_text.encode("utf-8"), shape=shape, fill_value=0.0)

        self.assertEqual(dense.shape, shape)
        self.assertEqual(float(dense[0, 0, 0]), 11.0)
        self.assertEqual(float(dense[0, 0, 1]), 22.0)
        self.assertEqual(float(dense[1, 0, 1]), 33.0)
        self.assertEqual(float(dense[1, 1, 1]), 0.0)

    def test_parses_xyz_value_csv(self) -> None:
        csv_text = "x,y,z,value\n1,2,3,7.5\n3,1,0,9.0\n"
        shape = (4, 4, 4)
        dense = volume_conversion.csv_bytes_to_dense_volume(csv_text.encode("utf-8"), shape=shape, fill_value=0.0)

        self.assertEqual(float(dense[1, 2, 3]), 7.5)
        self.assertEqual(float(dense[3, 1, 0]), 9.0)
        self.assertEqual(float(dense[0, 0, 0]), 0.0)

    def test_raises_on_out_of_bounds_coordinates(self) -> None:
        csv_text = "x,y,z,value\n10,0,0,1\n"
        with self.assertRaises(ValueError):
            volume_conversion.csv_bytes_to_dense_volume(csv_text.encode("utf-8"), shape=(4, 4, 4), fill_value=0.0)


@unittest.skipIf(volume_conversion.nib is None, "nibabel not installed")
class NiftiWriterTests(unittest.TestCase):
    def test_dense_to_nifti_preserves_shape_dtype_and_marker(self) -> None:
        volume = np.zeros((16, 16, 16), dtype=np.float32)
        volume[10, 12, 3] = 1234
        spacing = (1.5, 2.0, 2.5)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "test.nii.gz"
            volume_conversion.dense_to_nifti(
                volume_xyz=volume,
                spacing=spacing,
                output_path=out_path,
                dtype=np.int16,
                affine_orientation="RAS",
            )

            img = volume_conversion.nib.load(str(out_path))
            data = np.asarray(img.dataobj)
            self.assertEqual(tuple(data.shape), (16, 16, 16))
            self.assertEqual(data.dtype, np.int16)
            self.assertEqual(int(data[10, 12, 3]), 1234)
            np.testing.assert_allclose(np.diag(img.affine)[:3], np.asarray(spacing), atol=1e-6)

    def test_debug_volume_contains_reference_marker(self) -> None:
        shape = (64, 64, 64)
        volume, markers = volume_conversion.generate_orientation_debug_volume(shape=shape)

        marker_10_20_30 = next(
            (marker for marker in markers if marker["x"] == 10 and marker["y"] == 20 and marker["z"] == 30),
            None,
        )
        self.assertIsNotNone(marker_10_20_30)
        self.assertEqual(float(volume[10, 20, 30]), float(marker_10_20_30["value"]))


if __name__ == "__main__":
    unittest.main()
