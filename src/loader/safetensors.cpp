#include "metal_lm/safetensors.h"

#include "metal/metal_context.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <yyjson.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

namespace metal_lm {

const uint8_t* TensorView::host_bytes() const noexcept {
    if (!buffer) return nullptr;
    const auto* base = static_cast<const uint8_t*>(buffer->data());
    if (!base) return nullptr;
    return base + byte_offset;
}

namespace {

size_t align_up(size_t n, size_t align) {
    return (n + align - 1) & ~(align - 1);
}

DType parse_safetensors_dtype(std::string_view dt) {
    if (dt == "F32")  return DType::F32;
    if (dt == "F16")  return DType::F16;
    if (dt == "BF16") return DType::BF16;
    if (dt == "I32")  return DType::I32;
    if (dt == "U32")  return DType::U32;
    if (dt == "U8")   return DType::U8;
    throw std::runtime_error("Unsupported safetensors dtype: " + std::string(dt));
}

std::string read_file_str(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("Failed to open file: " + p.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

} // namespace

SafetensorsModel::~SafetensorsModel() = default;
SafetensorsModel::SafetensorsModel(SafetensorsModel&&) noexcept = default;
SafetensorsModel& SafetensorsModel::operator=(SafetensorsModel&&) noexcept = default;

void SafetensorsModel::load_shard(const metal::Device& device,
                                  const std::filesystem::path& file_path) {
    int fd = ::open(file_path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Failed to open safetensors file '" + file_path.string() +
                                 "': " + std::strerror(errno));
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        throw std::runtime_error("fstat failed on: " + file_path.string());
    }

    const size_t file_size = static_cast<size_t>(st.st_size);
    if (file_size < 8) {
        ::close(fd);
        throw std::runtime_error("Safetensors file too small: " + file_path.string());
    }

    const size_t page_size = device.info().page_size;
    const size_t mapped_len = align_up(file_size, page_size);

    void* mapped = ::mmap(nullptr, mapped_len, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        throw std::runtime_error("mmap failed on '" + file_path.string() +
                                 "': " + std::strerror(errno));
    }

    // Advise sequential access for initial warmup if needed; normal is best for random tensor reads.
    ::madvise(mapped, file_size, MADV_WILLNEED);

    // Wrap the page-aligned mmap directly into a zero-copy Metal buffer.
    auto mtl_buf = std::make_unique<metal::Buffer>(
        device.wrap_nocopy(mapped, mapped_len, [mapped, mapped_len]() {
            ::munmap(mapped, mapped_len);
        }));

    // Parse 8-byte little-endian header length.
    uint64_t header_len = 0;
    std::memcpy(&header_len, mapped, sizeof(uint64_t));
    if (header_len == 0 || 8 + header_len > file_size) {
        throw std::runtime_error("Invalid safetensors header length in: " + file_path.string());
    }

    const size_t data_offset = static_cast<size_t>(8 + header_len);
    const char* header_ptr = static_cast<const char*>(mapped) + 8;

    yyjson_read_err err{};
    yyjson_doc* doc = yyjson_read_opts(const_cast<char*>(header_ptr),
                                       static_cast<size_t>(header_len),
                                       0,
                                       nullptr,
                                       &err);
    if (!doc) {
        throw std::runtime_error("Failed to parse safetensors JSON header in '" +
                                 file_path.string() + "': " + (err.msg ? err.msg : "json error"));
    }

    struct DocGuard {
        yyjson_doc* d;
        ~DocGuard() { yyjson_doc_free(d); }
    } guard{doc};

    yyjson_val* root = yyjson_doc_get_root(doc);
    if (!root || !yyjson_is_obj(root)) {
        throw std::runtime_error("Safetensors header is not a JSON object");
    }

    const metal::Buffer* buf_ptr = mtl_buf.get();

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

        TensorView tv;
        tv.buffer = buf_ptr;
        tv.dtype = parse_safetensors_dtype({yyjson_get_str(dt_v), yyjson_get_len(dt_v)});

        size_t sidx = 0, smax = 0;
        yyjson_val* dim_v = nullptr;
        yyjson_arr_foreach(shape_v, sidx, smax, dim_v) {
            tv.shape.push_back(static_cast<int64_t>(yyjson_get_sint(dim_v)));
        }

        const uint64_t begin_off = yyjson_get_uint(yyjson_arr_get(offsets_v, 0));
        const uint64_t end_off = yyjson_get_uint(yyjson_arr_get(offsets_v, 1));
        if (end_off < begin_off || data_offset + end_off > file_size) {
            throw std::runtime_error("Out-of-bounds data_offsets for tensor: " + std::string(name));
        }

        tv.byte_offset = data_offset + static_cast<size_t>(begin_off);
        tv.byte_size = static_cast<size_t>(end_off - begin_off);

        const size_t expected_bytes = tv.numel() * dtype_size(tv.dtype);
        if (tv.byte_size != expected_bytes) {
            throw std::runtime_error("Tensor byte_size mismatch for '" + std::string(name) +
                                     "': header=" + std::to_string(tv.byte_size) +
                                     " expected=" + std::to_string(expected_bytes));
        }

        // Metal requires 4-16 byte alignment on setBuffer offsets for vectorized loads.
        // Real HF safetensors files are 8/16-byte aligned; copy only if misaligned.
        if (tv.byte_size > 0 && (tv.byte_offset % 16u) != 0u) {
            auto aligned_buf = std::make_unique<metal::Buffer>(
                device.create_buffer(tv.byte_size, metal::StorageMode::Shared));
            std::memcpy(aligned_buf->data(),
                        static_cast<const uint8_t*>(mapped) + tv.byte_offset,
                        tv.byte_size);
            tv.buffer = aligned_buf.get();
            tv.byte_offset = 0;
            aligned_fallbacks_.push_back(std::move(aligned_buf));
        }

        tensors_.emplace(std::string(name), std::move(tv));
    }

    Shard shard;
    shard.path = file_path;
    shard.buffer = std::move(mtl_buf);
    shard.file_size = file_size;
    shard.data_offset = data_offset;
    shards_.push_back(std::move(shard));
    total_mapped_bytes_ += file_size;
}

SafetensorsModel SafetensorsModel::load_single_file(const metal::Device& device,
                                                    const std::filesystem::path& file_path) {
    SafetensorsModel model;
    model.load_shard(device, file_path);
    return model;
}

SafetensorsModel SafetensorsModel::load_from_dir(const metal::Device& device,
                                                 const std::filesystem::path& model_dir) {
    auto index_path = model_dir / "model.safetensors.index.json";
    auto single_path = model_dir / "model.safetensors";

    if (std::filesystem::exists(index_path)) {
        std::string raw = read_file_str(index_path);
        yyjson_read_err err{};
        yyjson_doc* doc = yyjson_read_opts(raw.data(), raw.size(), 0, nullptr, &err);
        if (!doc) {
            throw std::runtime_error("Failed to parse " + index_path.string());
        }
        struct DocGuard {
            yyjson_doc* d;
            ~DocGuard() { yyjson_doc_free(d); }
        } guard{doc};

        yyjson_val* root = yyjson_doc_get_root(doc);
        yyjson_val* wmap = yyjson_obj_get(root, "weight_map");
        if (!wmap || !yyjson_is_obj(wmap)) {
            throw std::runtime_error("Missing weight_map in " + index_path.string());
        }

        std::set<std::string> shard_files;
        size_t idx = 0, max = 0;
        yyjson_val* k = nullptr;
        yyjson_val* v = nullptr;
        yyjson_obj_foreach(wmap, idx, max, k, v) {
            if (yyjson_is_str(v)) {
                shard_files.emplace(yyjson_get_str(v), yyjson_get_len(v));
            }
        }

        SafetensorsModel model;
        for (const auto& sf : shard_files) {
            model.load_shard(device, model_dir / sf);
        }
        return model;
    }

    if (std::filesystem::exists(single_path)) {
        return load_single_file(device, single_path);
    }

    // Fallback: load all *.safetensors files sorted alphabetically.
    std::vector<std::filesystem::path> found;
    for (const auto& entry : std::filesystem::directory_iterator(model_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
            found.push_back(entry.path());
        }
    }
    if (found.empty()) {
        throw std::runtime_error("No .safetensors files found in: " + model_dir.string());
    }
    std::sort(found.begin(), found.end());
    SafetensorsModel model;
    for (const auto& p : found) {
        model.load_shard(device, p);
    }
    return model;
}

bool SafetensorsModel::has(std::string_view name) const noexcept {
    return tensors_.find(std::string(name)) != tensors_.end();
}

const TensorView& SafetensorsModel::get(std::string_view name) const {
    auto it = tensors_.find(std::string(name));
    if (it == tensors_.end()) {
        throw std::runtime_error("Tensor not found in safetensors: " + std::string(name));
    }
    return it->second;
}

const TensorView* SafetensorsModel::try_get(std::string_view name) const noexcept {
    auto it = tensors_.find(std::string(name));
    return (it == tensors_.end()) ? nullptr : &it->second;
}

std::vector<std::string> SafetensorsModel::names() const {
    std::vector<std::string> out;
    out.reserve(tensors_.size());
    for (const auto& [k, _] : tensors_) out.push_back(k);
    std::sort(out.begin(), out.end());
    return out;
}

} // namespace metal_lm
