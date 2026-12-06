#include "m07_attention.cuh"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace sm120::resident;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct Buffer {
    T* pointer = nullptr;
    explicit Buffer(size_t size) { check(cudaMalloc(&pointer, size * sizeof(T))); }
    ~Buffer() { if (pointer) cudaFree(pointer); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void upload(const std::vector<T>& data) {
        check(cudaMemcpy(pointer, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
};

void fixture(size_t base, size_t count) {
    constexpr size_t heads = 4, kv_heads = 2, dim = 128;
    const size_t length = base + count;
    const size_t parts = attention_parts(length), tile = (length + parts - 1) / parts;
    std::vector<float> q(count * heads * dim), k(length * kv_heads * dim), v(k.size());
    for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(i * .019) * 0.9;
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = std::cos(i * .017) * 1.1;
        v[i] = std::sin(i * .023) - std::cos(i * .027);
    }
    Buffer<float> dq(q.size()), dk(k.size()), dv(v.size()), partial(count * heads * parts * (dim + 2)), out(q.size());
    dq.upload(q);
    dk.upload(k);
    dv.upload(v);
    partition_causal_attention<<<dim3(parts, heads, count), block, tile * sizeof(float)>>>(
        dq.pointer, dk.pointer, dv.pointer, partial.pointer, dim, kv_heads, heads / kv_heads, base, tile);
    check(cudaGetLastError());
    merge_causal_attention<<<dim3(heads,count),block>>>(partial.pointer, out.pointer, dim, parts);
    check(cudaGetLastError());
    std::vector<float> result(q.size());
    check(cudaMemcpy(result.data(), out.pointer, result.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double error = 0.0;
    for (size_t r = 0; r < count; ++r) {
        for (size_t h = 0; h < heads; ++h) {
            const size_t offset = (r * heads + h) * dim;
            const size_t kv_head = h / (heads / kv_heads);
            std::vector<double> probabilities(base + r + 1);
            for (size_t t = 0; t < probabilities.size(); ++t) {
                for (size_t d = 0; d < dim; ++d)
                    probabilities[t] += double(q[offset + d]) * k[(t * kv_heads + kv_head) * dim + d];
                probabilities[t] /= std::sqrt(double(dim));
            }
            const double max = *std::max_element(probabilities.begin(), probabilities.end());
            double denominator = 0.0;
            for (double& p : probabilities) denominator += p = std::exp(p - max);
            for (size_t d = 0; d < dim; ++d) {
                double numerator = 0.0;
                for (size_t t = 0; t < probabilities.size(); ++t)
                    numerator += probabilities[t] * v[(t * kv_heads + kv_head) * dim + d];
                if (!std::isfinite(result[offset + d])) throw std::runtime_error("nonfinite attention output");
                error = std::max(error, std::abs(numerator / denominator - result[offset + d]));
            }
        }
    }
    if (error > 2e-6) throw std::runtime_error("partitioned attention deviates from the CPU oracle");
    std::cout << "base=" << base << " M=" << count << " parts=" << parts << " max_abs=" << error << '\n';
}

int main() try {
    fixture(0, 1);
    fixture(253, 8);
    fixture(1020, 17);
    fixture(4093, 5);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
