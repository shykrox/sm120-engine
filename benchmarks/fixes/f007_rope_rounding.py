"""CPU-only RoPE rounding counterexample; does not execute or qualify CUDA."""
import ctypes
import json
import math
import platform
import struct

libm = ctypes.CDLL('libm.so.6')
for name in ('sinf', 'cosf'):
    func = getattr(libm, name)
    func.argtypes = [ctypes.c_float]
    func.restype = ctypes.c_float


def fp32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def bf16(value):
    bits = struct.unpack('<I', struct.pack('<f', value))[0]
    return struct.unpack('<f', struct.pack('<I', (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000))[0]


def result(sine, cosine):
    a, b = 0.099609375, 0.392578125
    return bf16(fp32(fp32(a * cosine) - fp32(b * sine)))


def main():
    angle = 616.0
    cpu_sine, cpu_cosine = libm.sinf(angle), libm.cosf(angle)
    double_sine, double_cosine = fp32(math.sin(angle)), fp32(math.cos(angle))
    print(json.dumps({'platform_libc': platform.libc_ver(), 'angle': angle,
                      'a_bf16': 0.099609375, 'b_bf16': 0.392578125,
                      'glibc_sinf_cosf_bf16': result(cpu_sine, cpu_cosine),
                      'double_then_fp32_bf16': result(double_sine, double_cosine),
                      'scope': 'CPU-only counterexample; not a CUDA model measurement'}, indent=2))


if __name__ == '__main__':
    main()
