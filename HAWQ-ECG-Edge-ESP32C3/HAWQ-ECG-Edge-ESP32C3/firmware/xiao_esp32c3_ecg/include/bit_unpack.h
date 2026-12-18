/**
 * Sub-Byte Bit-Unpacking Utilities for Byte-Addressable ESP32-C3 Flash (Section IV.C, Fig. 3).
 *
 * Unpacks 2-bit (4 weights/byte) and 4-bit (2 weights/byte) quantized weights
 * stored in standard uint8_t/int8_t containers on the fly.
 */

#ifndef BIT_UNPACK_H_
#define BIT_UNPACK_H_

#include <cstddef>
#include <cstdint>

namespace hawq {

// Unpack one byte containing 4 x 2-bit signed weights in [-2, +1]
inline void unpack_2bit_byte(uint8_t packed, int8_t out[4]) {
    out[0] = static_cast<int8_t>(((packed >> 6) & 0x03) - 2);
    out[1] = static_cast<int8_t>(((packed >> 4) & 0x03) - 2);
    out[2] = static_cast<int8_t>(((packed >> 2) & 0x03) - 2);
    out[3] = static_cast<int8_t>((packed & 0x03) - 2);
}

// Unpack one byte containing 2 x 4-bit signed weights in [-8, +7]
inline void unpack_4bit_byte(uint8_t packed, int8_t out[2]) {
    out[0] = static_cast<int8_t>(((packed >> 4) & 0x0F) - 8);
    out[1] = static_cast<int8_t>((packed & 0x0F) - 8);
}

// Dequantize a packed 2-bit buffer into float32/int8 scratch memory
inline void unpack_2bit_buffer(const uint8_t* src, int8_t* dst, size_t num_weights) {
    size_t idx = 0;
    size_t byte_idx = 0;
    while (idx < num_weights) {
        int8_t tmp[4];
        unpack_2bit_byte(src[byte_idx++], tmp);
        for (int k = 0; k < 4 && idx < num_weights; ++k) {
            dst[idx++] = tmp[k];
        }
    }
}

// Dequantize a packed 4-bit buffer into int8 scratch memory
inline void unpack_4bit_buffer(const uint8_t* src, int8_t* dst, size_t num_weights) {
    size_t idx = 0;
    size_t byte_idx = 0;
    while (idx < num_weights) {
        int8_t tmp[2];
        unpack_4bit_byte(src[byte_idx++], tmp);
        for (int k = 0; k < 2 && idx < num_weights; ++k) {
            dst[idx++] = tmp[k];
        }
    }
}

}  // namespace hawq

#endif  // BIT_UNPACK_H_
