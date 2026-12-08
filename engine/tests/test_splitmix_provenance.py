#!/usr/bin/env python3
"""Compare current helper to functions extracted from the pre-change Git base."""
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
BASE = '99b583799d1a4daadc3c5fc1f4823b70b4d46e86'


def extract_function(text, marker):
    begin = text.index(marker)
    brace = text.index('{', begin)
    depth = 1
    end = brace + 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[begin:end]


def old_function(path, marker):
    text = subprocess.check_output(['git', 'show', f'{BASE}:{path}'], cwd=ROOT, text=True)
    return extract_function(text, marker)


class SplitMixParity(unittest.TestCase):
    def test_original_functions_against_current_header(self):
        old_ple = old_function('engine/runtime/qwen4_ple.hpp', 'static uint64_t splitmix64(')
        old_pattern = old_function('benchmarks/mission-02/p2p.cu', '__host__ __device__ Word pattern(')
        current_pattern = extract_function((ROOT / 'benchmarks/mission-02/p2p.cu').read_text(),
                                           '__host__ __device__ Word pattern(')
        current_pattern = current_pattern.replace('Word pattern(', 'Word current_pattern(', 1)
        # Compile the actual historical function bodies in a separate test-only
        # translation unit.  Neither historical source body is copied into Git.
        source = r'''
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <iostream>
#include "splitmix64.hpp"
using Word = std::uint64_t;
#define __host__
#define __device__
''' + old_ple + '\n' + old_pattern + '\n' + current_pattern + r'''
int main() {
    constexpr std::array<Word, 12> edges{0,1,2,3,UINT64_MAX,UINT64_MAX-1,
      UINT64_C(0x7fffffffffffffff),UINT64_C(0x8000000000000000),
      UINT64_C(0x9e3779b97f4a7c15),UINT64_C(0x61c8864680b583eb),
      UINT64_C(0xaaaaaaaaaaaaaaaa),UINT64_C(0x5555555555555555)};
    std::uint64_t checked = 0;
    auto check = [&](Word value, Word seed) {
      if (splitmix64(value) != sm120::splitmix64_next(value) ||
          pattern(static_cast<std::size_t>(value), seed) != current_pattern(static_cast<std::size_t>(value), seed))
        return false;
      ++checked; return true;
    };
    for(auto x:edges) for(auto y:edges) if(!check(x,y)) return 1;
    Word x = 0x123456789abcdef0ULL;
    for(unsigned i=0;i<100000;++i) {
      x = x*6364136223846793005ULL + 1442695040888963407ULL;
      if(!check(x, x ^ UINT64_MAX)) return 2;
      if(!check(x, x+UINT64_C(0x9e3779b97f4a7c15))) return 3;
    }
    std::cout << "SplitMix parity checks=" << checked << " PASS\n";
}
'''
        with tempfile.TemporaryDirectory(prefix='sm120-splitmix-', dir='/dev/shm') as tmp:
            src = Path(tmp) / 'probe.cpp'
            exe = Path(tmp) / 'probe'
            src.write_text(source)
            subprocess.run(['podman', 'run', '--rm', '--network=none', '--pull=never',
                            '--read-only', '--cap-drop=ALL',
                            '-v', f'{ROOT / "engine/common"}:/headers:ro,z',
                            '-v', f'{tmp}:/scratch:rw,z', '--entrypoint', 'g++',
                            '711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60',
                            '-std=c++20', '-O2', '-I', '/headers', '/scratch/probe.cpp',
                            '-o', '/scratch/probe'], check=True)
            result = subprocess.run([str(exe)], check=True, text=True, capture_output=True)
            self.assertIn('checks=200144 PASS', result.stdout)
            print(result.stdout.strip())


if __name__ == '__main__':
    unittest.main()
