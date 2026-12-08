#pragma once

/*
 * SplitMix reference, written in 2015 by Sebastiano Vigna (vigna@acm.org).
 * Source: https://prng.di.unimi.it/splitmix.c
 * Source SHA-256 (retrieved 2026-12-08):
 * 920282fcf60da413d5d823b4049b4962db16816de59d5cc63507d816f2938742
 *
 * Written in 2015 by Sebastiano Vigna (vigna@acm.org)
 *
 * To the extent possible under law, the author has dedicated all copyright
 * and related and neighboring rights to this software to the public domain
 * worldwide.
 *
 * Permission to use, copy, modify, and/or distribute this software for any
 * purpose with or without fee is hereby granted.
 * THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
 * WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
 * MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
 * ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
 * WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
 * ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR
 * IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
 *
 * Adaptation: expose the finalizer and the incremented next value as stateless
 * functions; retain unsigned 64-bit arithmetic and permit CUDA device calls.
 */

#include <cstdint>

#ifdef __CUDACC__
#define SM120_SPLITMIX_HD __host__ __device__
#else
#define SM120_SPLITMIX_HD
#endif

namespace sm120 {
SM120_SPLITMIX_HD constexpr std::uint64_t splitmix64_mix(std::uint64_t z) noexcept {
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}
SM120_SPLITMIX_HD constexpr std::uint64_t splitmix64_next(std::uint64_t state) noexcept {
    return splitmix64_mix(state + UINT64_C(0x9e3779b97f4a7c15));
}
} // namespace sm120

#undef SM120_SPLITMIX_HD
