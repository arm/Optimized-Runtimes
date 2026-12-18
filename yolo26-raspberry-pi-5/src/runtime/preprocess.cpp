#include "preprocess.h"

#include <arm_neon.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "buffer_validation.h"
#include "model_contract.h"

namespace {

constexpr uint8_t kLetterboxValue = 114;
constexpr float kByteScale = 1.0F / 255.0F;

// Scalar pixels and padding use a lookup table so every byte value receives
// the same floating-point conversion without repeating division in the loops.
constexpr auto kNormalized = [] {
  std::array<float, 256> values{};
  for (size_t index = 0; index < values.size(); ++index)
    values[index] = static_cast<float>(index) / 255.0F;
  return values;
}();

// Normalize eight values at once for the vectorized body of each image row.
void StoreNormalized8(uint8x8_t bytes, float* output) {
  const uint16x8_t values = vmovl_u8(bytes);
  const float32x4_t scale = vdupq_n_f32(kByteScale);
  vst1q_f32(output, vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(values))), scale));
  vst1q_f32(output + 4, vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(values)), scale));
}

void StoreNormalized16(uint8x16_t bytes, float* output) {
  StoreNormalized8(vget_low_u8(bytes), output);
  StoreNormalized8(vget_high_u8(bytes), output + 8);
}

// Match the half-pixel coordinates and 11-bit weights used by OpenCV's
// uint8 INTER_LINEAR. Clamp each tap separately to replicate edge pixels.
constexpr uint32_t kUnit = 1U << 11;
struct Sample {
  size_t first;
  size_t second;
  uint32_t weight;
};

Sample SampleAt(size_t dst, size_t source_size, size_t dest_size, size_t stride) {
  const double scale = 1.0 / (static_cast<double>(dest_size) / static_cast<double>(source_size));
  const float position = static_cast<float>((static_cast<double>(dst) + 0.5) * scale - 0.5);
  const float base = std::floor(position);
  const size_t first = static_cast<size_t>(std::max(base, 0.0F));
  const size_t last = source_size - 1;
  return {std::min(first, last) * stride, std::min(base < 0 ? 0 : first + 1, last) * stride,
          static_cast<uint32_t>(std::lrint((position - base) * kUnit))};
}

// Keep the intermediate truncations. A single final rounding would change
// some pixels by one intensity level and can change detection scores.
uint32_t WeightedRow(const uint8_t* row, const Sample& x, uint32_t weight) {
  const uint32_t value = row[x.first] * (kUnit - x.weight) + row[x.second] * x.weight;
  return ((value >> 4) * weight) >> 16;
}

}  // namespace

arm_runtime_status PreprocessImage(pthreadpool_t pool, const uint8_t* image, size_t image_bytes,
                                   size_t height, size_t width, size_t row_stride_bytes,
                                   y26_native_pixel_format pixel_format, float* output,
                                   size_t output_bytes) {
  // Reject missing buffers, empty images, and output sizes that cannot contain
  // three equal float planes.
  if (!image || !output || !height || !width || output_bytes % (3 * sizeof(float))) {
    return ARM_RUNTIME_INVALID_ARGUMENT;
  }

  // Derive the square model resolution from the caller's output allocation.
  const size_t input_plane = output_bytes / (3 * sizeof(float));
  const size_t input_size = static_cast<size_t>(std::sqrt(static_cast<double>(input_plane)));
  if (input_size * input_size != input_plane || input_size > std::numeric_limits<uint32_t>::max() ||
      !yolo26::IsSupportedResolution(static_cast<uint32_t>(input_size)) ||
      (!pool && std::max(height, width) != input_size) ||
      std::max(height, width) > std::numeric_limits<uint32_t>::max() ||
      reinterpret_cast<uintptr_t>(output) % alignof(float) != 0 || pixel_format < Y26_NATIVE_BGR ||
      pixel_format > Y26_NATIVE_BGRX || output_bytes != 3 * input_plane * sizeof(float)) {
    return ARM_RUNTIME_INVALID_ARGUMENT;
  }

  // Validate the packed source layout before calculating its final byte. A row
  // may include trailing stride padding, but it must contain every image pixel.
  const size_t pixel_stride = pixel_format == Y26_NATIVE_BGRX ? 4 : 3;
  if (width > std::numeric_limits<size_t>::max() / pixel_stride ||
      row_stride_bytes < width * pixel_stride) {
    return ARM_RUNTIME_INVALID_ARGUMENT;
  }
  const size_t final_row_bytes = width * pixel_stride;
  if ((height - 1) > (std::numeric_limits<size_t>::max() - final_row_bytes) / row_stride_bytes) {
    return ARM_RUNTIME_INVALID_ARGUMENT;
  }
  const size_t required_image_bytes = (height - 1) * row_stride_bytes + final_row_bytes;
  if (image_bytes < required_image_bytes ||
      yolo26::BuffersOverlap(image, required_image_bytes, output, output_bytes)) {
    return ARM_RUNTIME_INVALID_ARGUMENT;
  }

  // Match Python's round-to-even geometry when mapping boxes back to the image.
  const size_t longest = std::max(height, width);
  const double scale = static_cast<double>(input_size) / static_cast<double>(longest);
  const auto scaled = [scale](size_t length) {
    const double pixels = std::nearbyint(static_cast<double>(length) * scale);
    return std::max(size_t{1}, static_cast<size_t>(pixels));
  };
  const size_t scaled_width = width == longest ? input_size : scaled(width);
  const size_t scaled_height = height == longest ? input_size : scaled(height);
  const float padding = kNormalized[kLetterboxValue];
  const size_t top = (input_size - scaled_height) / 2;
  const size_t left = (input_size - scaled_width) / 2;
  // Put the destination planes in source byte order for both paths.
  float* planes[] = {output, output + input_plane, output + 2 * input_plane};
  if (pixel_format != Y26_NATIVE_RGB) std::swap(planes[0], planes[2]);
  for (float*& plane : planes) {
    std::fill_n(plane, top * input_size, padding);
    std::fill(plane + (top + scaled_height) * input_size, plane + input_plane, padding);
    plane += top * input_size + left;
  }

  // Pad each portrait row as it is written. A one-pixel gap is all on the right.
  const auto pad_row = [=](size_t offset) {
    if (scaled_width == input_size) return;
    for (float* plane : planes) {
      std::fill_n(plane + offset - left, left, padding);
      std::fill_n(plane + offset + scaled_width, input_size - scaled_width - left, padding);
    }
  };

  if (longest != input_size) {
    // All workers share the column offsets. Each writes disjoint rows directly
    // into the existing input tensor, without a temporary resized image.
    std::array<Sample, yolo26::kSupportedResolutions.back()> columns;
    for (size_t x = 0; x < scaled_width; ++x)
      columns[x] = SampleAt(x, width, scaled_width, pixel_stride);
    const auto resize_rows = [=, &columns, &pad_row](size_t start, size_t count) {
      for (size_t y = start; y < start + count; ++y) {
        const size_t offset = y * input_size;
        pad_row(offset);
        const Sample rows = SampleAt(y, height, scaled_height, row_stride_bytes);
        const uint8_t* upper = image + rows.first;
        const uint8_t* lower = image + rows.second;
        for (size_t x = 0; x < scaled_width; ++x) {
          for (size_t c = 0; c < 3; ++c) {
            const uint32_t u = WeightedRow(upper + c, columns[x], kUnit - rows.weight);
            const uint32_t v = WeightedRow(lower + c, columns[x], rows.weight);
            planes[c][offset + x] = kNormalized[(u + v + 2) >> 2];
          }
        }
      }
    };
    pthreadpool_parallelize_1d_tile_1d(pool, resize_rows, scaled_height, 8);
    return ARM_RUNTIME_OK;
  }

  // Separate packed source channels into planar output. The scalar loop
  // handles any pixels left over after the NEON groups.
  for (size_t y = 0; y < height; ++y) {
    const uint8_t* source = image + y * row_stride_bytes;
    const size_t offset = y * input_size;
    pad_row(offset);
    size_t x = 0;
    if (pixel_format == Y26_NATIVE_BGRX) {
      // Each little-endian word holds one pixel. Extract its three color bytes
      // directly into 32-bit lanes for conversion to float.
      const auto scale = vdupq_n_f32(kByteScale);
      const auto mask = vdupq_n_u32(255);
      for (; x + 4 <= width; x += 4) {
        const auto pixels = vreinterpretq_u32_u8(vld1q_u8(source + 4 * x));
        const auto store = [mask, scale](uint32x4_t values, float* dst) {
          vst1q_f32(dst, vmulq_f32(vcvtq_f32_u32(vandq_u32(values, mask)), scale));
        };
        store(pixels, planes[0] + offset + x);
        store(vshrq_n_u32(pixels, 8), planes[1] + offset + x);
        store(vshrq_n_u32(pixels, 16), planes[2] + offset + x);
      }
    } else {
      for (; x + 16 <= width; x += 16) {
        const uint8x16x3_t pixels = vld3q_u8(source + 3 * x);
        for (size_t c = 0; c < 3; ++c) StoreNormalized16(pixels.val[c], planes[c] + offset + x);
      }
    }
    for (; x < width; ++x) {
      const uint8_t* pixel = source + pixel_stride * x;
      for (size_t c = 0; c < 3; ++c) planes[c][offset + x] = kNormalized[pixel[c]];
    }
  }
  return ARM_RUNTIME_OK;
}

extern "C" arm_runtime_status y26_native_preprocess_image_no_resize(
    const uint8_t* image, size_t image_bytes, size_t height, size_t width, size_t row_stride_bytes,
    y26_native_pixel_format pixel_format, float* output, size_t output_bytes) {
  return PreprocessImage(nullptr, image, image_bytes, height, width, row_stride_bytes, pixel_format,
                         output, output_bytes);
}
