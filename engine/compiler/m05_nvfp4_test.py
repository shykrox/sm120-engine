import io
import json
import math
import struct
import unittest

from m05_nvfp4 import (
    SafeTensor, decode_nvfp4, norm_ratio, p41_scale_offset, read_http_range,
)


class Response(io.BytesIO):
    status = 206
    headers = {"Content-Range": "bytes 7-10/32", "ETag": '"sample"'}
    read_calls = 0

    def read(self, size=-1):
        self.read_calls += 1
        return super().read(size)


class NVFP4Test(unittest.TestCase):
    def test_scale_divisor_and_nibble_order(self):
        # E4M3 0x40 is 2.0. The low nibble contributes first.
        packed = bytes([0xA7, 0x19, 0x38, 0x05, 0x64, 0x2F, 0xD1, 0xCE])
        rows = decode_nvfp4(packed, b"\x40", 8.0)
        self.assertEqual(rows, [1.5, -0.25, -0.125, 0.125, 0.0, 0.375, 0.75, 0.0,
                                0.5, 1.0, -1.5, 0.25, 0.125, -0.75, -1.0, -0.5])
        self.assertEqual(math.copysign(1, rows[4]), -1)
        self.assertEqual(decode_nvfp4(bytes([0x11] * 8), b"\x01", 1)[0], 2**-10)
        for invalid in (b"\x7f", b"\x80", b"\xff"):
            with self.assertRaises(ValueError):
                decode_nvfp4(packed, invalid, 8.0)

    def test_layout_crosses_k_and_row_tiles(self):
        self.assertEqual(p41_scale_offset(0, 0, 128), 0)
        self.assertEqual(p41_scale_offset(32, 1, 128), 5)
        self.assertEqual(p41_scale_offset(1, 4, 128), 528)
        self.assertEqual(p41_scale_offset(127, 3, 128), 511)
        self.assertEqual(p41_scale_offset(128, 0, 128), 1024)

    def test_norm_ratio_reconstructs_original_channel_basis(self):
        self.assertEqual(norm_ratio([2.0, 6.0], [1.0, 3.0]), [2.0, 2.0])
        with self.assertRaises(ValueError):
            norm_ratio([0.0], [1.0])

    def test_safetensors_row_bounds(self):
        header = json.dumps({"w": {"dtype": "U8", "shape": [3, 2],
                                   "data_offsets": [0, 6]}}).encode()
        raw = struct.pack("<Q", len(header)) + header + bytes(range(6))
        source = SafeTensor(lambda start, count: raw[start:start + count], len(raw))
        self.assertEqual(source.slice("w", "U8", (3, 2), 1, 2), b"\x02\x03\x04\x05")
        with self.assertRaises(ValueError):
            source.slice("w", "BF16", (3, 2), 0, 1)
        with self.assertRaises(ValueError):
            source.slice("w", "U8", (3, 2), 2, 2)

    def test_range_rejects_unsolicited_whole_file_and_wrong_object(self):
        def exact(*args, **kwargs):
            return Response(b"test")

        self.assertEqual(read_http_range(exact, "https://example.test/weights", 7, 4, 32,
                                         '"sample"'), b"test")

        for status, headers in ((200, Response.headers),
                                (206, {**Response.headers, "Content-Range": "bytes 0-3/32"}),
                                (206, {**Response.headers, "ETag": '"other"'})):
            with self.subTest(status=status, headers=headers):
                rejected = Response(b"test")
                rejected.status, rejected.headers = status, headers
                with self.assertRaises(ValueError):
                    read_http_range(lambda *a, **k: rejected, "https://example.test/weights",
                                    7, 4, 32, '"sample"')
                self.assertEqual(rejected.read_calls, 0)

        with self.assertRaises(ValueError):
            read_http_range(lambda *a, **k: Response(b"cut"), "https://example.test/weights",
                            7, 4, 32, '"sample"')


if __name__ == "__main__":
    unittest.main()
