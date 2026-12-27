#include "metal_lm/quantizer.h"
#include "metal_lm/types.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <yyjson.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace metal_lm {

namespace {

constexpr uint64_t kMaxSafetensorsHeaderBytes = 256ull * 1024 * 1024;

size_t checked_mul_size(size_t a, size_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        throw std::overflow_error(std::string("size_t overflow computing ") + what);
    }
    return a * b;
}

size_t checked_add_size(size_t a, size_t b, const char* what) {
    if (b > std::numeric_limits<size_t>::max() - a) {
        throw std::overflow_error(std::string("size_t overflow computing ") + what);
    }
    return a + b;
}

size_t checked_tensor_bytes(const std::vector<int64_t>& shape, DType dtype, std::string_view name) {
    const size_t elem_sz = dtype_size(dtype);
    if (shape.empty()) return 0;
    size_t n = 1;
    for (int64_t d : shape) {
        if (d < 0) {
            throw std::runtime_error("Negative dimension in safetensors tensor: " + std::string(name));
        }
        const size_t ud = static_cast<size_t>(d);
        if (ud == 0) return 0;
        if (n > std::numeric_limits<size_t>::max() / ud) {
            throw std::runtime_error("Dimension overflow in safetensors tensor: " + std::string(name));
        }
        n *= ud;
    }
    if (n > std::numeric_limits<size_t>::max() / elem_sz) {
        throw std::runtime_error("Byte size overflow in safetensors tensor: " + std::string(name));
    }
    return n * elem_sz;
}

struct MappedFile {
    void* data = nullptr;
    size_t size = 0;

    MappedFile() = default;
    ~MappedFile() { close(); }

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& o) noexcept : data(o.data), size(o.size) {
        o.data = nullptr;
        o.size = 0;
    }
    MappedFile& operator=(MappedFile&& o) noexcept {
        if (this != &o) {
            close();
            data = o.data;
            size = o.size;
            o.data = nullptr;
            o.size = 0;
        }
        return *this;
    }

    void close() noexcept {
        if (data && data != MAP_FAILED) {
            ::munmap(data, size);
            data = nullptr;
            size = 0;
        }
    }

    static MappedFile open_readonly(const std::filesystem::path& p) {
        int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("Failed to open '" + p.string() + "': " + std::strerror(errno));
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            ::close(fd);
            throw std::runtime_error("fstat failed on: " + p.string());
        }
        if (st.st_size < 8) {
            ::close(fd);
            throw std::runtime_error("Safetensors file too small: " + p.string());
        }
        const size_t fsz = static_cast<size_t>(st.st_size);
        void* ptr = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (ptr == MAP_FAILED) {
            throw std::runtime_error("mmap failed on '" + p.string() + "': " + std::strerror(errno));
        }
        ::madvise(ptr, fsz, MADV_SEQUENTIAL);
        MappedFile mf;
        mf.data = ptr;
        mf.size = fsz;
        return mf;
    }
};

struct InputTensorMeta {
    std::string name;
    DType dtype = DType::BF16;
    std::vector<int64_t> shape;
    size_t shard_idx = 0;
    size_t file_offset = 0;
    size_t byte_size = 0;
};

struct OutputPieceMeta {
    std::string name;
    DType dtype = DType::BF16;
    std::vector<int64_t> shape;
    size_t byte_size = 0;
};

struct WorkItem {
    InputTensorMeta input;
    bool quantize = false;
    DType scale_dtype = DType::BF16;
    std::vector<OutputPieceMeta> pieces;  // 1 if passthrough, 3 (weight, scales, biases) if quantized
    size_t total_out_bytes = 0;
    bool all_16_aligned = true;
};

DType parse_st_dtype(std::string_view dt) {
    if (dt == "F32")     return DType::F32;
    if (dt == "F16")     return DType::F16;
    if (dt == "BF16")    return DType::BF16;
    if (dt == "I32")     return DType::I32;
    if (dt == "U32")     return DType::U32;
    if (dt == "U8")      return DType::U8;
    if (dt == "F8_E4M3") return DType::F8_E4M3;
    throw std::runtime_error("Unsupported safetensors dtype: " + std::string(dt));
}

const char* st_dtype_str(DType dt) {
    switch (dt) {
        case DType::F32:  return "F32";
        case DType::F16:  return "F16";
        case DType::BF16: return "BF16";
        case DType::I32:  return "I32";
        case DType::U32:  return "U32";
        case DType::U8:   return "U8";
        case DType::F8_E4M3: return "F8_E4M3";
    }
    throw std::runtime_error("Unknown dtype");
}

std::string read_file_str(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("Failed to open file: " + p.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void pread_exact(int fd, void* dst, size_t n, off_t offset, const std::filesystem::path& p) {
    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n) {
        ssize_t got = ::pread(fd, out + done, n - done, offset + static_cast<off_t>(done));
        if (got <= 0) {
            throw std::runtime_error("Failed reading header from '" + p.string() + "': " +
                                     (got < 0 ? std::strerror(errno) : "unexpected EOF"));
        }
        done += static_cast<size_t>(got);
    }
}

std::vector<std::filesystem::path> discover_shards(const std::filesystem::path& input_dir) {
    auto index_path = input_dir / "model.safetensors.index.json";
    auto single_path = input_dir / "model.safetensors";

    if (std::filesystem::exists(index_path)) {
        std::string raw = read_file_str(index_path);
        yyjson_read_err err{};
        yyjson_doc* doc = yyjson_read_opts(raw.data(), raw.size(), 0, nullptr, &err);
        if (!doc) {
            throw std::runtime_error("Failed to parse " + index_path.string());
        }
        struct Guard { yyjson_doc* d; ~Guard() { yyjson_doc_free(d); } } g{doc};
        yyjson_val* root = yyjson_doc_get_root(doc);
        yyjson_val* wmap = yyjson_obj_get(root, "weight_map");
        if (!wmap || !yyjson_is_obj(wmap)) {
            throw std::runtime_error("Missing weight_map in " + index_path.string());
        }
        std::set<std::string> shard_names;
        size_t idx = 0, max = 0;
        yyjson_val* k = nullptr;
        yyjson_val* v = nullptr;
        yyjson_obj_foreach(wmap, idx, max, k, v) {
            if (yyjson_is_str(v)) {
                shard_names.emplace(yyjson_get_str(v), yyjson_get_len(v));
            }
        }
        std::vector<std::filesystem::path> paths;
        paths.reserve(shard_names.size());
        const auto base_dir = std::filesystem::weakly_canonical(input_dir);
        for (const auto& s : shard_names) {
            std::filesystem::path rel(s);
            if (rel.empty() || rel.is_absolute()) {
                throw std::runtime_error("Invalid shard path in weight_map: " + s);
            }
            for (const auto& part : rel) {
                if (part == "..") {
                    throw std::runtime_error("Path traversal rejected in weight_map: " + s);
                }
            }
            const auto candidate = std::filesystem::weakly_canonical(input_dir / rel);
            auto base_it = base_dir.begin();
            auto cand_it = candidate.begin();
            for (; base_it != base_dir.end(); ++base_it, ++cand_it) {
                if (cand_it == candidate.end() || *cand_it != *base_it) {
                    throw std::runtime_error("Path traversal rejected in weight_map (escapes input_dir): " + s);
                }
            }
            paths.push_back(input_dir / rel);
        }
        return paths;
    }

    if (std::filesystem::exists(single_path)) {
        return {single_path};
    }

    std::vector<std::filesystem::path> found;
    for (const auto& entry : std::filesystem::directory_iterator(input_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
            found.push_back(entry.path());
        }
    }
    if (found.empty()) {
        throw std::runtime_error("No .safetensors files found in: " + input_dir.string());
    }
    std::sort(found.begin(), found.end());
    return found;
}

// Pass 1 helper: reads ONLY the JSON header of a shard (never touches weight pages).
size_t scan_shard_header(const std::filesystem::path& path,
                         size_t shard_idx,
                         std::vector<InputTensorMeta>& out) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Failed to open '" + path.string() + "': " + std::strerror(errno));
    }
    struct FdGuard {
        int fd = -1;
        ~FdGuard() {
            if (fd >= 0) ::close(fd);
        }
        void close() noexcept {
            if (fd >= 0) {
                ::close(fd);
                fd = -1;
            }
        }
    } fd_guard{fd};

    struct stat st{};
    if (::fstat(fd_guard.fd, &st) != 0) {
        throw std::runtime_error("fstat failed on: " + path.string());
    }
    if (st.st_size < 8) {
        throw std::runtime_error("Safetensors file too small: " + path.string());
    }
    const size_t file_size = static_cast<size_t>(st.st_size);

    uint64_t header_len = 0;
    pread_exact(fd_guard.fd, &header_len, sizeof(uint64_t), 0, path);
    if (header_len == 0 || header_len > kMaxSafetensorsHeaderBytes ||
        header_len > file_size - 8u) {
        throw std::runtime_error("Invalid safetensors header in: " + path.string());
    }
    std::string hdr(static_cast<size_t>(header_len), '\0');
    pread_exact(fd_guard.fd, hdr.data(), static_cast<size_t>(header_len), 8, path);
    fd_guard.close();

    const size_t data_offset = static_cast<size_t>(8 + header_len);
    yyjson_read_err err{};
    yyjson_doc* doc = yyjson_read_opts(hdr.data(), hdr.size(), 0, nullptr, &err);
    if (!doc) {
        throw std::runtime_error("Failed to parse safetensors JSON header in: " + path.string());
    }
    struct Guard { yyjson_doc* d; ~Guard() { yyjson_doc_free(d); } } g{doc};

    yyjson_val* root = yyjson_doc_get_root(doc);
    if (!root || !yyjson_is_obj(root)) {
        throw std::runtime_error("Safetensors header is not a JSON object");
    }

    size_t idx = 0, max = 0;
    yyjson_val* key = nullptr;
    yyjson_val* val = nullptr;
    yyjson_obj_foreach(root, idx, max, key, val) {
        std::string_view name(yyjson_get_str(key), yyjson_get_len(key));
        if (name == "__metadata__") continue;

        if (!yyjson_is_obj(val)) {
            throw std::runtime_error("Invalid tensor entry in safetensors: " + std::string(name));
        }

        yyjson_val* dt_v = yyjson_obj_get(val, "dtype");
        yyjson_val* shape_v = yyjson_obj_get(val, "shape");
        yyjson_val* offsets_v = yyjson_obj_get(val, "data_offsets");
        if (!dt_v || !yyjson_is_str(dt_v) || !shape_v || !yyjson_is_arr(shape_v) ||
            !offsets_v || !yyjson_is_arr(offsets_v) || yyjson_arr_size(offsets_v) != 2) {
            throw std::runtime_error("Malformed tensor metadata for: " + std::string(name));
        }

        InputTensorMeta t;
        t.name = std::string(name);
        t.dtype = parse_st_dtype({yyjson_get_str(dt_v), yyjson_get_len(dt_v)});
        t.shard_idx = shard_idx;

        size_t sidx = 0, smax = 0;
        yyjson_val* dim_v = nullptr;
        yyjson_arr_foreach(shape_v, sidx, smax, dim_v) {
            if (!yyjson_is_uint(dim_v)) {
                throw std::runtime_error("Invalid negative or non-integer dimension for: " + t.name);
            }
            const uint64_t d = yyjson_get_uint(dim_v);
            if (d > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                throw std::runtime_error("Dimension overflows int64 for: " + t.name);
            }
            t.shape.push_back(static_cast<int64_t>(d));
        }
        yyjson_val* off0_v = yyjson_arr_get(offsets_v, 0);
        yyjson_val* off1_v = yyjson_arr_get(offsets_v, 1);
        if (!yyjson_is_uint(off0_v) || !yyjson_is_uint(off1_v)) {
            throw std::runtime_error("Invalid non-uint data_offsets for: " + t.name);
        }
        const uint64_t begin_off = yyjson_get_uint(off0_v);
        const uint64_t end_off = yyjson_get_uint(off1_v);
        if (end_off < begin_off || end_off > file_size - data_offset) {
            throw std::runtime_error("Out-of-bounds data_offsets for: " + t.name);
        }
        t.file_offset = data_offset + static_cast<size_t>(begin_off);
        t.byte_size = static_cast<size_t>(end_off - begin_off);

        const size_t expected_bytes = checked_tensor_bytes(t.shape, t.dtype, t.name);
        if (t.byte_size != expected_bytes) {
            throw std::runtime_error("Tensor byte_size mismatch for '" + t.name +
                                     "': header=" + std::to_string(t.byte_size) +
                                     " expected=" + std::to_string(expected_bytes));
        }
        out.push_back(std::move(t));
    }

    return file_size;
}

bool ends_with(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() &&
           s.substr(s.size() - suffix.size()) == suffix;
}

bool should_quantize_tensor(const InputTensorMeta& t, uint32_t group_size, bool quantize_embeddings) {
    if (t.shape.size() != 2 && t.shape.size() != 3) return false;
    if (t.dtype != DType::BF16 && t.dtype != DType::F16 && t.dtype != DType::F32) return false;
    if (!ends_with(t.name, ".weight")) return false;
    if (!quantize_embeddings &&
        (t.name == "model.embed_tokens.weight" || t.name == "lm_head.weight" ||
         t.name == "language_model.model.embed_tokens.weight" ||
         t.name == "language_model.lm_head.weight")) {
        return false;
    }
    const int64_t K = t.shape.back();
    if (K <= 0 || (static_cast<uint64_t>(K) % group_size) != 0u) return false;
    return true;
}

inline float load_elem_f32(const uint8_t* row_ptr, DType dt, size_t idx) {
    if (dt == DType::BF16) {
        uint16_t h;
        std::memcpy(&h, row_ptr + idx * 2u, 2u);
        return bf16_to_fp32(h);
    }
    if (dt == DType::F16) {
        uint16_t h;
        std::memcpy(&h, row_ptr + idx * 2u, 2u);
        return fp16_to_fp32(h);
    }
    float f;
    std::memcpy(&f, row_ptr + idx * 4u, 4u);
    return f;
}

inline uint16_t store_f32_to_16(float x, DType out_dt) {
    return (out_dt == DType::F16) ? fp32_to_fp16(x) : fp32_to_bf16(x);
}

inline float load_16_to_f32(uint16_t h, DType out_dt) {
    return (out_dt == DType::F16) ? fp16_to_fp32(h) : bf16_to_fp32(h);
}

void quantize_rows(const uint8_t* in_base,
                   DType in_dtype,
                   size_t K,
                   DType scale_dt,
                   uint32_t bits,
                   uint32_t group_size,
                   uint32_t* dst_q,
                   uint16_t* dst_s,
                   uint16_t* dst_b,
                   size_t row_begin,
                   size_t row_end) {
    const uint32_t pack_factor = 32u / bits;
    const size_t packed_K = K / pack_factor;
    const size_t num_groups = K / group_size;
    const uint32_t q_max_u = (1u << bits) - 1u;
    const float q_max_f = static_cast<float>(q_max_u);
    const size_t in_elem_bytes = dtype_size(in_dtype);

    std::vector<float> group_vals(group_size);

    for (size_t r = row_begin; r < row_end; ++r) {
        const uint8_t* in_row = in_base + r * K * in_elem_bytes;
        uint32_t* q_row = dst_q + r * packed_K;
        uint16_t* s_row = dst_s + r * num_groups;
        uint16_t* b_row = dst_b + r * num_groups;

        for (size_t g = 0; g < num_groups; ++g) {
            const size_t k0 = g * group_size;
            float w_min = std::numeric_limits<float>::infinity();
            float w_max = -std::numeric_limits<float>::infinity();

            for (uint32_t i = 0; i < group_size; ++i) {
                float v = load_elem_f32(in_row, in_dtype, k0 + i);
                if (!std::isfinite(v)) v = 0.0f;
                group_vals[i] = v;
                if (v < w_min) w_min = v;
                if (v > w_max) w_max = v;
            }
            if (!std::isfinite(w_min) || !std::isfinite(w_max)) {
                w_min = 0.0f;
                w_max = 0.0f;
            }

            const float range = w_max - w_min;
            const float raw_scale = (range > 0.0f) ? (range / q_max_f) : 0.0f;
            const uint16_t s_h = store_f32_to_16(raw_scale, scale_dt);
            const uint16_t b_h = store_f32_to_16(w_min, scale_dt);
            s_row[g] = s_h;
            b_row[g] = b_h;

            const float s_act = load_16_to_f32(s_h, scale_dt);
            const float b_act = load_16_to_f32(b_h, scale_dt);
            const float inv_s = (std::isfinite(s_act) && s_act > 0.0f) ? (1.0f / s_act) : 0.0f;

            const size_t word_base = k0 / pack_factor;
            const uint32_t words_in_group = group_size / pack_factor;
            for (uint32_t w = 0; w < words_in_group; ++w) {
                uint32_t packed = 0u;
                const uint32_t elem_base = w * pack_factor;
                for (uint32_t sub = 0; sub < pack_factor; ++sub) {
                    const float val = group_vals[elem_base + sub];
                    const float scaled = std::clamp((val - b_act) * inv_s, 0.0f, q_max_f);
                    const uint32_t q = std::min(q_max_u, static_cast<uint32_t>(std::lrintf(scaled)));
                    packed |= (q << (sub * bits));
                }
                q_row[word_base + w] = packed;
            }
        }
    }
}

void write_updated_config(const std::filesystem::path& input_cfg_path,
                          const std::filesystem::path& output_cfg_path,
                          uint32_t bits,
                          uint32_t group_size) {
    std::string raw = read_file_str(input_cfg_path);
    yyjson_read_err rerr{};
    yyjson_doc* doc = yyjson_read_opts(raw.data(), raw.size(), 0, nullptr, &rerr);
    if (!doc) {
        throw std::runtime_error("Failed to parse " + input_cfg_path.string() + ": " +
                                 (rerr.msg ? rerr.msg : "json error"));
    }
    struct DocGuard { yyjson_doc* d; ~DocGuard() { yyjson_doc_free(d); } } dg{doc};

    yyjson_mut_doc* mdoc = yyjson_doc_mut_copy(doc, nullptr);
    if (!mdoc) throw std::runtime_error("Failed to clone config.json document");
    struct MutGuard { yyjson_mut_doc* d; ~MutGuard() { yyjson_mut_doc_free(d); } } mg{mdoc};

    yyjson_mut_val* root = yyjson_mut_doc_get_root(mdoc);
    if (!root || !yyjson_mut_is_obj(root)) {
        throw std::runtime_error("config.json root is not a JSON object");
    }

    yyjson_mut_obj_remove_key(root, "quantization");
    yyjson_mut_obj_remove_key(root, "quantization_config");
    yyjson_mut_val* qobj = yyjson_mut_obj(mdoc);
    yyjson_mut_obj_add_uint(mdoc, qobj, "bits", bits);
    yyjson_mut_obj_add_uint(mdoc, qobj, "group_size", group_size);
    yyjson_mut_obj_add_val(mdoc, root, "quantization", qobj);

    yyjson_write_err werr{};
    size_t out_len = 0;
    char* json_str = yyjson_mut_write_opts(mdoc, YYJSON_WRITE_PRETTY_TWO_SPACES, nullptr, &out_len, &werr);
    if (!json_str) {
        throw std::runtime_error("Failed to serialize config.json: " +
                                 std::string(werr.msg ? werr.msg : "write error"));
    }
    struct StrGuard { char* p; ~StrGuard() { std::free(p); } } sg{json_str};

    std::ofstream out(output_cfg_path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("Failed to create " + output_cfg_path.string());
    out.write(json_str, static_cast<std::streamsize>(out_len));
    out.put('\n');
    if (!out) throw std::runtime_error("Failed while writing " + output_cfg_path.string());
}

std::string build_safetensors_header(const std::vector<const WorkItem*>& items) {
    yyjson_mut_doc* doc = yyjson_mut_doc_new(nullptr);
    if (!doc) throw std::runtime_error("Failed to allocate yyjson_mut_doc");
    struct MutGuard { yyjson_mut_doc* d; ~MutGuard() { yyjson_mut_doc_free(d); } } mg{doc};

    yyjson_mut_val* root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);

    yyjson_mut_val* meta = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_str(doc, meta, "format", "pt");
    yyjson_mut_obj_add_val(doc, root, "__metadata__", meta);

    uint64_t running_offset = 0;
    for (const WorkItem* item : items) {
        for (const auto& p : item->pieces) {
            yyjson_mut_val* entry = yyjson_mut_obj(doc);
            yyjson_mut_obj_add_str(doc, entry, "dtype", st_dtype_str(p.dtype));

            yyjson_mut_val* shape_arr = yyjson_mut_arr(doc);
            for (int64_t d : p.shape) {
                yyjson_mut_arr_add_sint(doc, shape_arr, d);
            }
            yyjson_mut_obj_add_val(doc, entry, "shape", shape_arr);

            yyjson_mut_val* off_arr = yyjson_mut_arr(doc);
            yyjson_mut_arr_add_uint(doc, off_arr, running_offset);
            running_offset += static_cast<uint64_t>(p.byte_size);
            yyjson_mut_arr_add_uint(doc, off_arr, running_offset);
            yyjson_mut_obj_add_val(doc, entry, "data_offsets", off_arr);

            yyjson_mut_obj_add_val(doc, root, p.name.c_str(), entry);
        }
    }

    yyjson_write_err werr{};
    size_t raw_hdr_len = 0;
    char* raw_hdr = yyjson_mut_write_opts(doc, 0, nullptr, &raw_hdr_len, &werr);
    if (!raw_hdr) throw std::runtime_error("Failed to serialize safetensors header");
    struct StrGuard { char* p; ~StrGuard() { std::free(p); } } sg{raw_hdr};

    // Pad JSON header with trailing spaces so (8 + header.size()) % 16 == 0.
    std::string header(raw_hdr, raw_hdr_len);
    const size_t rem = (8u + header.size()) % 16u;
    if (rem != 0u) {
        header.append(16u - rem, ' ');
    }
    return header;
}

void write_sharded_index(const std::filesystem::path& index_path,
                         const std::vector<std::pair<std::string, std::string>>& weight_map,
                         uint64_t total_tensor_bytes) {
    yyjson_mut_doc* doc = yyjson_mut_doc_new(nullptr);
    if (!doc) throw std::runtime_error("Failed to allocate yyjson_mut_doc");
    struct MutGuard { yyjson_mut_doc* d; ~MutGuard() { yyjson_mut_doc_free(d); } } mg{doc};

    yyjson_mut_val* root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);

    yyjson_mut_val* meta = yyjson_mut_obj(doc);
    yyjson_mut_obj_add_uint(doc, meta, "total_size", total_tensor_bytes);
    yyjson_mut_obj_add_val(doc, root, "metadata", meta);

    yyjson_mut_val* wmap = yyjson_mut_obj(doc);
    for (const auto& [tensor_name, shard_file] : weight_map) {
        yyjson_mut_obj_add_str(doc, wmap, tensor_name.c_str(), shard_file.c_str());
    }
    yyjson_mut_obj_add_val(doc, root, "weight_map", wmap);

    yyjson_write_err werr{};
    size_t out_len = 0;
    char* json_str = yyjson_mut_write_opts(doc, YYJSON_WRITE_PRETTY_TWO_SPACES, nullptr, &out_len, &werr);
    if (!json_str) throw std::runtime_error("Failed to serialize safetensors index JSON");
    struct StrGuard { char* p; ~StrGuard() { std::free(p); } } sg{json_str};

    std::ofstream out(index_path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("Failed to create " + index_path.string());
    out.write(json_str, static_cast<std::streamsize>(out_len));
    out.put('\n');
    if (!out) throw std::runtime_error("Failed while writing " + index_path.string());
}

std::string shard_filename(size_t idx_1based, size_t total_shards) {
    if (total_shards <= 1u) return "model.safetensors";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "model-%05zu-of-%05zu.safetensors", idx_1based, total_shards);
    return std::string(buf);
}

void write_bytes_chunked(std::ofstream& out, const uint8_t* ptr, size_t bytes,
                         const std::filesystem::path& path) {
    constexpr size_t kChunk = 4ull * 1024 * 1024;
    size_t off = 0;
    while (off < bytes) {
        const size_t n = std::min(kChunk, bytes - off);
        out.write(reinterpret_cast<const char*>(ptr + off), static_cast<std::streamsize>(n));
        if (!out) {
            throw std::runtime_error("Write failure while writing: " + path.string());
        }
        off += n;
    }
}

// Advises macOS VM to drop fully consumed read-only pages of a finished tensor from page cache.
void release_consumed_pages(const uint8_t* ptr, size_t len, size_t page_size) noexcept {
    if (len < page_size) return;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t start = (addr + page_size - 1u) & ~(page_size - 1u);
    const uintptr_t end = (addr + len) & ~(page_size - 1u);
    if (end > start) {
        ::madvise(reinterpret_cast<void*>(start), static_cast<size_t>(end - start), MADV_DONTNEED);
    }
}

} // namespace

QuantizeResult quantize_model(const std::filesystem::path& input_dir,
                              const std::filesystem::path& output_dir,
                              const QuantizeOptions& options) {
    const uint32_t bits = options.bits;
    const uint32_t group_size = options.group_size;
    const bool quantize_embeddings = options.quantize_embeddings;
    const size_t max_shard_bytes =
        (options.max_shard_bytes > 0) ? options.max_shard_bytes : (4ull * 1024 * 1024 * 1024);

    if (bits != 4u && bits != 8u) {
        throw std::invalid_argument("Unsupported quantization bits: " + std::to_string(bits) +
                                    " (supported: 4, 8)");
    }
    if (group_size != 32u && group_size != 64u && group_size != 128u) {
        throw std::invalid_argument("Unsupported quantization group_size: " +
                                    std::to_string(group_size) + " (supported: 32, 64, 128)");
    }
    const auto cfg_in = input_dir / "config.json";
    if (!std::filesystem::exists(cfg_in)) {
        throw std::runtime_error("Missing config.json in input_dir: " + input_dir.string());
    }
    if (std::filesystem::weakly_canonical(input_dir) ==
        std::filesystem::weakly_canonical(output_dir)) {
        throw std::invalid_argument("output_dir must be different from input_dir");
    }

    const auto t0 = std::chrono::steady_clock::now();

    // ========================================================================
    // PASS 1: Header-only metadata scan & output shard planning (zero weight I/O)
    // ========================================================================
    auto shard_paths = discover_shards(input_dir);
    std::vector<InputTensorMeta> in_metas;
    size_t total_input_bytes = 0;
    for (size_t s = 0; s < shard_paths.size(); ++s) {
        total_input_bytes += scan_shard_header(shard_paths[s], s, in_metas);
    }

    for (const auto& m : in_metas) {
        if (m.dtype == DType::U32 && m.name.ends_with(".weight")) {
            throw std::runtime_error(
                "Input model appears to be already quantized (found U32 tensor '" + m.name +
                "'). Quantize from a BF16/FP16 source checkpoint instead.");
        }
    }

    std::filesystem::create_directories(output_dir);

    const uint32_t pack_factor = 32u / bits;
    std::vector<WorkItem> items;
    items.reserve(in_metas.size());

    size_t quantized_count = 0;
    for (auto& m : in_metas) {
        WorkItem wi;
        wi.input = std::move(m);
        wi.quantize = should_quantize_tensor(wi.input, group_size, quantize_embeddings);

        if (!wi.quantize) {
            OutputPieceMeta p;
            p.name = wi.input.name;
            p.dtype = wi.input.dtype;
            p.shape = wi.input.shape;
            p.byte_size = wi.input.byte_size;
            wi.all_16_aligned = (p.byte_size % 16u) == 0u;
            wi.total_out_bytes = p.byte_size;
            wi.pieces.push_back(std::move(p));
        } else {
            ++quantized_count;
            const bool is_3d = (wi.input.shape.size() == 3u);
            const size_t E = is_3d ? static_cast<size_t>(wi.input.shape[0]) : 1u;
            const size_t N_dim = is_3d ? static_cast<size_t>(wi.input.shape[1])
                                       : static_cast<size_t>(wi.input.shape[0]);
            const size_t N_rows = checked_mul_size(E, N_dim, "quantized rows");
            const size_t K = static_cast<size_t>(wi.input.shape.back());
            const size_t packed_K = K / pack_factor;
            const size_t num_groups = K / group_size;
            wi.scale_dtype = (wi.input.dtype == DType::F16) ? DType::F16 : DType::BF16;

            const std::string base = wi.input.name.substr(0, wi.input.name.size() - 7u);

            OutputPieceMeta pw;
            pw.name = wi.input.name;
            pw.dtype = DType::U32;
            pw.shape = is_3d ? std::vector<int64_t>{static_cast<int64_t>(E), static_cast<int64_t>(N_dim), static_cast<int64_t>(packed_K)}
                             : std::vector<int64_t>{static_cast<int64_t>(N_dim), static_cast<int64_t>(packed_K)};
            pw.byte_size = checked_mul_size(checked_mul_size(N_rows, packed_K, "packed weight elements"),
                                            sizeof(uint32_t), "packed weight bytes");

            OutputPieceMeta ps;
            ps.name = base + ".scales";
            ps.dtype = wi.scale_dtype;
            ps.shape = is_3d ? std::vector<int64_t>{static_cast<int64_t>(E), static_cast<int64_t>(N_dim), static_cast<int64_t>(num_groups)}
                             : std::vector<int64_t>{static_cast<int64_t>(N_dim), static_cast<int64_t>(num_groups)};
            ps.byte_size = checked_mul_size(checked_mul_size(N_rows, num_groups, "scale elements"),
                                            sizeof(uint16_t), "scale bytes");

            OutputPieceMeta pb;
            pb.name = base + ".biases";
            pb.dtype = wi.scale_dtype;
            pb.shape = ps.shape;
            pb.byte_size = ps.byte_size;

            wi.all_16_aligned = ((pw.byte_size % 16u) == 0u) &&
                                ((ps.byte_size % 16u) == 0u) &&
                                ((pb.byte_size % 16u) == 0u);
            wi.total_out_bytes = checked_add_size(
                checked_add_size(pw.byte_size, ps.byte_size, "quantized total bytes"),
                pb.byte_size, "quantized total bytes");
            wi.pieces.push_back(std::move(pw));
            wi.pieces.push_back(std::move(ps));
            wi.pieces.push_back(std::move(pb));
        }

        items.push_back(std::move(wi));
    }

    // Order work items by input shard (for single-pass mmap locality), with 16-byte-multiple
    // items first inside each shard so Metal zero-copy alignment holds cleanly.
    std::stable_sort(items.begin(), items.end(), [](const WorkItem& a, const WorkItem& b) {
        if (a.input.shard_idx != b.input.shard_idx) return a.input.shard_idx < b.input.shard_idx;
        if (a.all_16_aligned != b.all_16_aligned) return a.all_16_aligned;
        return a.input.name < b.input.name;
    });

    // Partition items into output shards capped at `max_shard_bytes`.
    std::vector<std::vector<const WorkItem*>> out_shards;
    {
        std::vector<const WorkItem*> cur;
        size_t cur_bytes = 0;
        for (const auto& wi : items) {
            if (!cur.empty() && (cur_bytes + wi.total_out_bytes) > max_shard_bytes) {
                out_shards.push_back(std::move(cur));
                cur.clear();
                cur_bytes = 0;
            }
            cur.push_back(&wi);
            cur_bytes += wi.total_out_bytes;
        }
        if (!cur.empty()) out_shards.push_back(std::move(cur));
    }

    // Ensure 16-byte-aligned items come first within each output shard as well.
    for (auto& shard_items : out_shards) {
        std::stable_sort(shard_items.begin(), shard_items.end(),
                         [](const WorkItem* a, const WorkItem* b) {
                             if (a->all_16_aligned != b->all_16_aligned) {
                                 return a->all_16_aligned;
                             }
                             return false;
                         });
    }

    // ========================================================================
    // PASS 2: True out-of-core streaming — quantize 1 tensor at a time into
    //         reusable scratch buffers, write directly to disk, evict pages.
    // ========================================================================
    const unsigned int hw_threads =
        std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    const size_t page_size = static_cast<size_t>(::getpagesize());

    // Single reusable scratch buffers: peak RAM = O(largest single tensor)!
    std::vector<uint32_t> scratch_q;
    std::vector<uint16_t> scratch_s;
    std::vector<uint16_t> scratch_b;

    size_t active_in_shard = std::numeric_limits<size_t>::max();
    MappedFile active_map;

    auto ensure_shard_mapped = [&](size_t s_idx) -> const uint8_t* {
        if (active_in_shard != s_idx) {
            active_map.close();
            active_map = MappedFile::open_readonly(shard_paths[s_idx]);
            active_in_shard = s_idx;
        }
        return static_cast<const uint8_t*>(active_map.data);
    };

    const size_t total_out_shards = out_shards.size();
    const size_t total_tensors = items.size();
    size_t done_tensors = 0;
    size_t total_output_bytes = 0;
    uint64_t total_tensor_data_bytes = 0;
    std::vector<std::pair<std::string, std::string>> weight_map;

    for (size_t os_idx = 0; os_idx < total_out_shards; ++os_idx) {
        const auto& shard_items = out_shards[os_idx];
        const std::string fname = shard_filename(os_idx + 1u, total_out_shards);
        const auto out_path = output_dir / fname;

        const std::string header = build_safetensors_header(shard_items);

        std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
        if (!out) {
            throw std::runtime_error("Failed to create output safetensors file: " + out_path.string());
        }

        const uint64_t hdr_len_u64 = static_cast<uint64_t>(header.size());
        out.write(reinterpret_cast<const char*>(&hdr_len_u64), sizeof(uint64_t));
        out.write(header.data(), static_cast<std::streamsize>(header.size()));
        if (!out) {
            throw std::runtime_error("Write failure writing header to: " + out_path.string());
        }
        total_output_bytes += sizeof(uint64_t) + header.size();

        for (const WorkItem* wi : shard_items) {
            const uint8_t* shard_base = ensure_shard_mapped(wi->input.shard_idx);
            const uint8_t* src_ptr = shard_base + wi->input.file_offset;

            if (!wi->quantize) {
                if (wi->input.byte_size > 0) {
                    write_bytes_chunked(out, src_ptr, wi->input.byte_size, out_path);
                }
            } else {
                const bool is_3d = (wi->input.shape.size() == 3u);
                const size_t N = is_3d ? checked_mul_size(static_cast<size_t>(wi->input.shape[0]),
                                                          static_cast<size_t>(wi->input.shape[1]),
                                                          "quantizer N")
                                       : static_cast<size_t>(wi->input.shape[0]);
                const size_t K = static_cast<size_t>(wi->input.shape.back());
                const size_t packed_K = K / pack_factor;
                const size_t num_groups = K / group_size;

                scratch_q.resize(checked_mul_size(N, packed_K, "scratch_q"));
                scratch_s.resize(checked_mul_size(N, num_groups, "scratch_s"));
                scratch_b.resize(checked_mul_size(N, num_groups, "scratch_b"));

                if (hw_threads > 1u && N >= 64u && (K >= 65536u / N)) {
                    const size_t n_threads = std::min<size_t>(hw_threads, N);
                    std::vector<std::thread> workers;
                    std::vector<std::exception_ptr> errors(n_threads);
                    workers.reserve(n_threads);
                    for (size_t ti = 0; ti < n_threads; ++ti) {
                        const size_t r0 = (N * ti) / n_threads;
                        const size_t r1 = (N * (ti + 1u)) / n_threads;
                        workers.emplace_back([&, ti, r0, r1]() {
                            try {
                                quantize_rows(src_ptr, wi->input.dtype, K, wi->scale_dtype,
                                              bits, group_size,
                                              scratch_q.data(), scratch_s.data(), scratch_b.data(),
                                              r0, r1);
                            } catch (...) {
                                errors[ti] = std::current_exception();
                            }
                        });
                    }
                    for (auto& th : workers) th.join();
                    for (auto& ep : errors) {
                        if (ep) std::rethrow_exception(ep);
                    }
                } else {
                    quantize_rows(src_ptr, wi->input.dtype, K, wi->scale_dtype,
                                  bits, group_size,
                                  scratch_q.data(), scratch_s.data(), scratch_b.data(),
                                  0, N);
                }

                write_bytes_chunked(out, reinterpret_cast<const uint8_t*>(scratch_q.data()),
                                    wi->pieces[0].byte_size, out_path);
                write_bytes_chunked(out, reinterpret_cast<const uint8_t*>(scratch_s.data()),
                                    wi->pieces[1].byte_size, out_path);
                write_bytes_chunked(out, reinterpret_cast<const uint8_t*>(scratch_b.data()),
                                    wi->pieces[2].byte_size, out_path);
            }

            // Drop consumed input weight pages so RSS stays O(largest_tensor)
            release_consumed_pages(src_ptr, wi->input.byte_size, page_size);

            for (const auto& p : wi->pieces) {
                weight_map.emplace_back(p.name, fname);
            }
            total_output_bytes += wi->total_out_bytes;
            total_tensor_data_bytes += static_cast<uint64_t>(wi->total_out_bytes);
            ++done_tensors;

            if (options.on_progress) {
                options.on_progress(done_tensors, total_tensors, total_output_bytes, wi->input.name);
            }
        }

        out.flush();
        if (!out) {
            throw std::runtime_error("Write failure flushing: " + out_path.string());
        }
    }

    active_map.close();

    if (total_out_shards > 1u) {
        write_sharded_index(output_dir / "model.safetensors.index.json",
                            weight_map,
                            total_tensor_data_bytes);
    }

    write_updated_config(cfg_in, output_dir / "config.json", bits, group_size);

    const char* aux_files[] = {
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "decision.json",
        "decision_template.jinja",
    };
    for (const char* fname : aux_files) {
        const auto src = input_dir / fname;
        if (std::filesystem::exists(src)) {
            std::filesystem::copy_file(src, output_dir / fname,
                                       std::filesystem::copy_options::overwrite_existing);
        }
    }

    const auto t1 = std::chrono::steady_clock::now();

    QuantizeResult res{};
    res.num_tensors_total = total_tensors;
    res.num_tensors_quantized = quantized_count;
    res.num_output_shards = total_out_shards;
    res.input_bytes = total_input_bytes;
    res.output_bytes = total_output_bytes;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

} // namespace metal_lm
