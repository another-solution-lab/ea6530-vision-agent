// Fast C++ OpenCV preprocess (FP16 LUT) & YOLO26s one-to-one postprocess for EA6530 NPU.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

struct Yolo26Det {
    float x0, y0, x1, y1;
    float score;
    int32_t class_id;
};

static uint16_t g_u8_to_fp16[256];
static float g_fp16_to_f32[65536];
static bool g_tables_ready = false;

static uint16_t f32_to_fp16_scalar(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    uint32_t sign = (bits >> 31) & 1u;
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp < -14) {
        if (exp < -24) return static_cast<uint16_t>(sign << 15);
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        uint32_t frac = mant >> shift;
        return static_cast<uint16_t>((sign << 15) | frac);
    }
    if (exp > 15) return static_cast<uint16_t>((sign << 15) | 0x7C00u);
    uint32_t he = static_cast<uint32_t>(exp + 15);
    uint32_t hf = (mant + 0x1000u) >> 13;
    if (hf == 0x400u) { hf = 0; he += 1; }
    return static_cast<uint16_t>((sign << 15) | (he << 10) | (hf & 0x3FFu));
}

static float fp16_to_f32_scalar(uint16_t h) {
    uint32_t sign = (h >> 15) & 1u;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign << 31;
        } else {
            // subnormal
            float v = static_cast<float>(mant) * (1.0f / 16777216.0f); // 2^-24
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7F800000u | (mant << 13);
    } else {
        f = (sign << 31) | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

static void init_tables() {
    if (g_tables_ready) return;
    for (int i = 0; i < 256; ++i) {
        g_u8_to_fp16[i] = f32_to_fp16_scalar(static_cast<float>(i) / 255.0f);
    }
    for (int i = 0; i < 65536; ++i) {
        g_fp16_to_f32[i] = fp16_to_f32_scalar(static_cast<uint16_t>(i));
    }
    g_tables_ready = true;
}

static int letterbox_mat_to_fp16(const cv::Mat& bgr, int dst_w, int dst_h,
                                 uint16_t* out_chw_fp16,
                                 int* out_src_w, int* out_src_h,
                                 float* out_ratio, int* out_pad_left, int* out_pad_top) {
    init_tables();
    if (bgr.empty() || bgr.channels() != 3) return -1;
    const int src_w = bgr.cols;
    const int src_h = bgr.rows;
    const float ratio = std::min(static_cast<float>(dst_h) / src_h,
                                 static_cast<float>(dst_w) / src_w);
    const int new_w = std::max(1, static_cast<int>(src_w * ratio));
    const int new_h = std::max(1, static_cast<int>(src_h * ratio));
    const int pad_left = (dst_w - new_w) / 2;
    const int pad_top = (dst_h - new_h) / 2;

    cv::Mat resized;
    cv::resize(bgr, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

    const size_t plane = static_cast<size_t>(dst_w) * dst_h;
    const uint16_t pad_val = g_u8_to_fp16[114];
    std::fill(out_chw_fp16, out_chw_fp16 + 3 * plane, pad_val);

    uint16_t* dst_r = out_chw_fp16;
    uint16_t* dst_g = out_chw_fp16 + plane;
    uint16_t* dst_b = out_chw_fp16 + 2 * plane;

    for (int y = 0; y < new_h; ++y) {
        const cv::Vec3b* src_row = resized.ptr<cv::Vec3b>(y);
        const size_t row_off = static_cast<size_t>(y + pad_top) * dst_w + pad_left;
        uint16_t* rr = dst_r + row_off;
        uint16_t* gg = dst_g + row_off;
        uint16_t* bb = dst_b + row_off;
        for (int x = 0; x < new_w; ++x) {
            bb[x] = g_u8_to_fp16[src_row[x][0]];
            gg[x] = g_u8_to_fp16[src_row[x][1]];
            rr[x] = g_u8_to_fp16[src_row[x][2]];
        }
    }

    *out_src_w = src_w;
    *out_src_h = src_h;
    *out_ratio = ratio;
    *out_pad_left = pad_left;
    *out_pad_top = pad_top;
    return 0;
}

extern "C" int yolo26_preprocess_file(const char* path, int dst_w, int dst_h,
                                      uint16_t* out_chw_fp16,
                                      int* out_src_w, int* out_src_h,
                                      float* out_ratio, int* out_pad_left, int* out_pad_top) {
    cv::Mat bgr = cv::imread(path, cv::IMREAD_COLOR | cv::IMREAD_RETRY_SOFTDEC);
    if (bgr.empty()) return -1;
    return letterbox_mat_to_fp16(bgr, dst_w, dst_h, out_chw_fp16,
                                 out_src_w, out_src_h, out_ratio, out_pad_left, out_pad_top);
}

extern "C" int yolo26_preprocess_bytes(const uint8_t* data, int len, int dst_w, int dst_h,
                                       uint16_t* out_chw_fp16,
                                       int* out_src_w, int* out_src_h,
                                       float* out_ratio, int* out_pad_left, int* out_pad_top) {
    cv::_InputArray arr(data, len);
    cv::Mat bgr = cv::imdecode(arr, cv::IMREAD_COLOR);
    if (bgr.empty()) return -1;
    return letterbox_mat_to_fp16(bgr, dst_w, dst_h, out_chw_fp16,
                                 out_src_w, out_src_h, out_ratio, out_pad_left, out_pad_top);
}

extern "C" int yolo26_postprocess_fp16(const uint16_t* feat_fp16, int num_boxes, int num_classes,
                                       float conf_thresh, int src_w, int src_h,
                                       float ratio, int pad_left, int pad_top,
                                       Yolo26Det* out_dets, int max_dets) {
    init_tables();
    std::vector<Yolo26Det> cands;
    cands.reserve(64);

    // Quick integer threshold for positive FP16 values (monotonically ordered as uint16 for >= 0!)
    const uint16_t thresh_h = f32_to_fp16_scalar(conf_thresh);

    for (int i = 0; i < num_boxes; ++i) {
        uint16_t best_h = 0;
        int best_c = -1;
        for (int c = 0; c < num_classes; ++c) {
            const uint16_t h = feat_fp16[static_cast<size_t>(4 + c) * num_boxes + i];
            // Positive FP16 has sign bit 0 (h < 0x8000) and compares monotonically as uint16
            if (h < 0x8000u && h >= thresh_h && h > best_h) {
                best_h = h;
                best_c = c;
            }
        }
        if (best_c < 0) continue;
        float score = g_fp16_to_f32[best_h];
        if (score < conf_thresh) continue;

        float x0 = g_fp16_to_f32[feat_fp16[static_cast<size_t>(0) * num_boxes + i]];
        float y0 = g_fp16_to_f32[feat_fp16[static_cast<size_t>(1) * num_boxes + i]];
        float x1 = g_fp16_to_f32[feat_fp16[static_cast<size_t>(2) * num_boxes + i]];
        float y1 = g_fp16_to_f32[feat_fp16[static_cast<size_t>(3) * num_boxes + i]];

        x0 = (x0 - pad_left) / ratio;
        y0 = (y0 - pad_top) / ratio;
        x1 = (x1 - pad_left) / ratio;
        y1 = (y1 - pad_top) / ratio;

        x0 = std::max(0.0f, std::min(x0, static_cast<float>(src_w)));
        y0 = std::max(0.0f, std::min(y0, static_cast<float>(src_h)));
        x1 = std::max(0.0f, std::min(x1, static_cast<float>(src_w)));
        y1 = std::max(0.0f, std::min(y1, static_cast<float>(src_h)));
        if (x1 <= x0 + 1.0f || y1 <= y0 + 1.0f) continue;

        cands.push_back(Yolo26Det{x0, y0, x1, y1, score, best_c});
    }

    std::sort(cands.begin(), cands.end(),
              [](const Yolo26Det& a, const Yolo26Det& b) { return a.score > b.score; });

    int n = std::min(max_dets, static_cast<int>(cands.size()));
    for (int i = 0; i < n; ++i) {
        out_dets[i] = cands[i];
    }
    return n;
}
