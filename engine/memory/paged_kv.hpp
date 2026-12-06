#pragma once
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace sm120 {
class PagedKV {
    static constexpr size_t page_size = 16;
    struct Page {
        std::vector<float> keys, values;
        explicit Page(size_t elements) : keys(elements), values(elements) {}
    };
    size_t width = 0, capacity = 0, length = 0;
    std::vector<Page> pages;

public:
    void configure(size_t width_, size_t capacity_) {
        if (width || !width_ || !capacity_) throw std::logic_error("Invalid KV configuration");
        width = width_;
        capacity = capacity_;
        pages.reserve((capacity - 1) / page_size + 1);
    }
    void append(const std::vector<float>& k, const std::vector<float>& v) {
        if (length >= capacity || k.size() != width || v.size() != width)
            throw std::runtime_error("Invalid KV append");
        if (length % page_size == 0) pages.emplace_back(page_size * width);
        auto offset = (length % page_size) * width;
        std::copy(k.begin(), k.end(), pages.back().keys.begin() + offset);
        std::copy(v.begin(), v.end(), pages.back().values.begin() + offset);
        ++length;
    }
    size_t size() const noexcept { return length; }

    void truncate(size_t prefix) {
        if (prefix > length) throw std::out_of_range("Cannot extend KV by truncation");
        const auto retained = prefix ? (prefix - 1) / page_size + 1 : 0;
        pages.erase(pages.begin() + retained, pages.end());
        length = prefix;
    }

    const float* key(size_t position) const {
        if (position >= length) throw std::out_of_range("KV key outside committed rows");
        return pages[position / page_size].keys.data() + (position % page_size) * width;
    }
    const float* value(size_t position) const {
        if (position >= length) throw std::out_of_range("KV value outside committed rows");
        return pages[position / page_size].values.data() + (position % page_size) * width;
    }
};
}
