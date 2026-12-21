#pragma once
#include <cstdint>
#include <ostream>
#include <string>
#include <vector>

namespace arena {
using Bytes = std::vector<std::uint8_t>;

struct UartWrite {
    std::string device;
    Bytes bytes;
};

namespace detail {
inline void write_uart(std::ostream& output, const std::vector<UartWrite>& writes) {
    static constexpr char hex[] = "0123456789abcdef";
    bool has_bytes = false;
    for (const auto& write : writes) {
        if (write.bytes.empty()) continue;
        if (!has_bytes) output << " UART";
        has_bytes = true;
        output << ' ' << write.device << ' ';
        for (auto byte : write.bytes) {
            output << hex[byte >> 4] << hex[byte & 15];
        }
    }
}

inline int hex_digit(char ch) {
    if ('0' <= ch && ch <= '9') return ch - '0';
    if ('a' <= ch && ch <= 'f') return ch - 'a' + 10;
    return -1;
}

inline bool decode_uart(const std::string& encoded, Bytes& bytes) {
    if (encoded.size() % 2) return false;
    bytes.clear();
    bytes.reserve(encoded.size() / 2);
    for (std::size_t i = 0; i < encoded.size(); i += 2) {
        const int high = hex_digit(encoded[i]), low = hex_digit(encoded[i + 1]);
        if (high < 0 || low < 0) return false;
        bytes.push_back(static_cast<std::uint8_t>(high * 16 + low));
    }
    return true;
}
}  // namespace detail
}  // namespace arena
