// MES20 native image preprocessing for the configured CN-CLIP encoder.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

static int preprocess(const char* path, const uint16_t* normalization, uint16_t* output,
                      char* error, size_t capacity, bool nearest_even) {
    constexpr int side = 224;
    constexpr int plane = side * side;
    try {
        cv::Mat image = cv::imread(path, cv::IMREAD_COLOR | cv::IMREAD_RETRY_SOFTDEC);
        if (image.empty()) throw std::runtime_error("Cannot decode image");
        float scale = static_cast<float>(side) / std::max(image.cols, image.rows);
        int width = std::max(1, static_cast<int>(std::round(image.cols * scale)));
        int height = std::max(1, static_cast<int>(std::round(image.rows * scale)));
        if (nearest_even) {
            const double ratio = static_cast<double>(side) / std::max(image.cols, image.rows);
            width = std::max(1, static_cast<int>(std::nearbyint(image.cols * ratio)));
            height = std::max(1, static_cast<int>(std::nearbyint(image.rows * ratio)));
        }
        cv::Mat thumb;
        cv::resize(image, thumb, cv::Size(width, height), 0, 0, cv::INTER_CUBIC);
        const int left = (side - width) / 2;
        const int top = (side - height) / 2;
        // Materialize the profile-specific 16-bit input directly in RGB / CHW order.
        for (int c = 0; c < 3; ++c) {
            uint16_t* dst = output + c * plane;
            const uint16_t* lookup = normalization + 256 * c;
            std::fill(dst, dst + plane, lookup[114]);
            for (int y = 0; y < height; ++y) {
                const auto* src = thumb.ptr<cv::Vec3b>(y);
                auto* row = dst + (y + top) * side + left;
                for (int x = 0; x < width; ++x) row[x] = lookup[src[x][2 - c]];
            }
        }
        return 0;
    } catch (const std::exception& failure) {
        std::snprintf(error, capacity, "%s", failure.what());
        return -1;
    }
}

extern "C" int clip_preprocess(const char* path, const uint16_t* lut, uint16_t* output,
                               char* error, size_t capacity) {
    return preprocess(path, lut, output, error, capacity, false);
}

extern "C" int clip_preprocess_a16w8(const char* path, const uint16_t* lut, uint16_t* output,
                                    char* error, size_t capacity) {
    return preprocess(path, lut, output, error, capacity, true);
}
