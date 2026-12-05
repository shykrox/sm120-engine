import json
from pathlib import Path
import struct
import tempfile
import unittest

from m06_modelopt import MAGIC, emit_projection, swizzle_scales


class ModelOptImportTest(unittest.TestCase):
    def test_exact_scale_positions_across_k_and_n_tiles(self):
        rows, width = 192, 128
        logical = bytearray(rows * width // 16)
        for row, group, value in [(0, 0, 1), (32, 1, 2), (36, 5, 3), (127, 7, 4), (128, 0, 5)]:
            logical[row * 8 + group] = value
        packed = swizzle_scales(logical, rows, width)
        self.assertEqual(len(packed), 2048)
        self.assertEqual({i: x for i, x in enumerate(packed) if x},
                         {0: 1, 5: 2, 581: 3, 1023: 4, 1024: 5})

    def test_projection_preserves_codes_and_calibration(self):
        weight = bytes(range(256)) * 16
        scales = bytes(range(64)) * 8
        weight_scale = struct.pack('<f', 0.00023)
        input_scale = struct.pack('<f', 0.00115)
        with tempfile.TemporaryDirectory(prefix='m06-modelopt-test-') as name:
            path = Path(name) / 'projection.p4'
            emit_projection(path, 64, 128, weight, scales, weight_scale, input_scale)
            result = path.read_bytes()
            self.assertEqual(result[:32], MAGIC + struct.pack('<QQ', 64, 128) + weight_scale + input_scale)
            self.assertEqual(result[32:32 + len(weight)], weight)
            self.assertEqual(result[32 + len(weight):][512:516], scales[4:8])
            self.assertEqual(result[32 + len(weight):][8:12], bytes(4))
            with self.assertRaises(ValueError):
                emit_projection(path, 64, 128, weight, scales, weight_scale, bytes(4))


if __name__ == '__main__':
    unittest.main()
