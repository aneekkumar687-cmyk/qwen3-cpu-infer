#include "infer/gguf.hpp"

#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace infer {
namespace {

class ByteReader {
public:
    explicit ByteReader(std::span<const std::byte> bytes) noexcept
        : bytes_(bytes) {}

    [[nodiscard]] std::size_t pos() const noexcept { return pos_; }
    [[nodiscard]] std::size_t size() const noexcept { return bytes_.size(); }

    void skip(std::size_t n) {
        if (pos_ > bytes_.size() || n > bytes_.size() - pos_) {
            throw std::runtime_error("GGUF parse error: unexpected end of file while skipping");
        }
        pos_ += n;
    }

    template <typename T>
    [[nodiscard]] T read_le() {
        static_assert(std::is_trivially_copyable_v<T>);
        if (pos_ > bytes_.size() || sizeof(T) > bytes_.size() - pos_) {
            throw std::runtime_error("GGUF parse error: unexpected end of file");
        }
        T val{};
        std::memcpy(&val, bytes_.data() + pos_, sizeof(T));
        pos_ += sizeof(T);
        return val;
    }

    [[nodiscard]] std::string read_string() {
        const std::uint64_t len = read_le<std::uint64_t>();
        if (pos_ > bytes_.size() || len > bytes_.size() - pos_) {
            throw std::runtime_error("GGUF parse error: string extends past end of file");
        }
        std::string s(reinterpret_cast<const char*>(bytes_.data() + pos_), static_cast<std::size_t>(len));
        pos_ += static_cast<std::size_t>(len);
        return s;
    }

private:
    std::span<const std::byte> bytes_;
    std::size_t pos_ = 0;
};

[[nodiscard]] std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) noexcept {
    if (alignment <= 1) return value;
    const std::uint64_t rem = value % alignment;
    return rem == 0 ? value : value + (alignment - rem);
}

[[nodiscard]] GGUFValue read_gguf_value(ByteReader& r, GGUFValueType vtype) {
    GGUFValue out;
    out.type = vtype;
    switch (vtype) {
        case GGUFValueType::UINT8:   out.data = r.read_le<std::uint8_t>(); break;
        case GGUFValueType::INT8:    out.data = r.read_le<std::int8_t>(); break;
        case GGUFValueType::UINT16:  out.data = r.read_le<std::uint16_t>(); break;
        case GGUFValueType::INT16:   out.data = r.read_le<std::int16_t>(); break;
        case GGUFValueType::UINT32:  out.data = r.read_le<std::uint32_t>(); break;
        case GGUFValueType::INT32:   out.data = r.read_le<std::int32_t>(); break;
        case GGUFValueType::FLOAT32: out.data = r.read_le<float>(); break;
        case GGUFValueType::BOOL:    out.data = (r.read_le<std::uint8_t>() != 0); break;
        case GGUFValueType::STRING:  out.data = r.read_string(); break;
        case GGUFValueType::UINT64:  out.data = r.read_le<std::uint64_t>(); break;
        case GGUFValueType::INT64:   out.data = r.read_le<std::int64_t>(); break;
        case GGUFValueType::FLOAT64: out.data = r.read_le<double>(); break;
        case GGUFValueType::ARRAY: {
            const auto elem_type = static_cast<GGUFValueType>(r.read_le<std::uint32_t>());
            const std::uint64_t count = r.read_le<std::uint64_t>();
            switch (elem_type) {
                case GGUFValueType::STRING: {
                    std::vector<std::string> arr;
                    arr.reserve(static_cast<std::size_t>(count));
                    for (std::uint64_t i = 0; i < count; ++i) arr.push_back(r.read_string());
                    out.data = std::move(arr);
                    break;
                }
                case GGUFValueType::INT32: {
                    std::vector<std::int32_t> arr;
                    arr.reserve(static_cast<std::size_t>(count));
                    for (std::uint64_t i = 0; i < count; ++i) arr.push_back(r.read_le<std::int32_t>());
                    out.data = std::move(arr);
                    break;
                }
                case GGUFValueType::UINT32: {
                    std::vector<std::uint32_t> arr;
                    arr.reserve(static_cast<std::size_t>(count));
                    for (std::uint64_t i = 0; i < count; ++i) arr.push_back(r.read_le<std::uint32_t>());
                    out.data = std::move(arr);
                    break;
                }
                case GGUFValueType::FLOAT32: {
                    std::vector<float> arr;
                    arr.reserve(static_cast<std::size_t>(count));
                    for (std::uint64_t i = 0; i < count; ++i) arr.push_back(r.read_le<float>());
                    out.data = std::move(arr);
                    break;
                }
                case GGUFValueType::UINT64: {
                    std::vector<std::uint64_t> arr;
                    arr.reserve(static_cast<std::size_t>(count));
                    for (std::uint64_t i = 0; i < count; ++i) arr.push_back(r.read_le<std::uint64_t>());
                    out.data = std::move(arr);
                    break;
                }
                case GGUFValueType::INT64: {
                    std::vector<std::int64_t> arr;
                    arr.reserve(static_cast<std::size_t>(count));
                    for (std::uint64_t i = 0; i < count; ++i) arr.push_back(r.read_le<std::int64_t>());
                    out.data = std::move(arr);
                    break;
                }
                case GGUFValueType::UINT8:
                case GGUFValueType::INT8:
                case GGUFValueType::BOOL:
                    r.skip(static_cast<std::size_t>(count));
                    break;
                case GGUFValueType::UINT16:
                case GGUFValueType::INT16:
                    r.skip(static_cast<std::size_t>(count) * 2);
                    break;
                case GGUFValueType::FLOAT64:
                    r.skip(static_cast<std::size_t>(count) * 8);
                    break;
                default:
                    throw std::runtime_error("GGUF parse error: unsupported array element type");
            }
            break;
        }
        default:
            throw std::runtime_error("GGUF parse error: unknown metadata value type");
    }
    return out;
}

} // namespace

const char* ggml_type_name(GGMLType type) noexcept {
    switch (type) {
        case GGMLType::F32:  return "F32";
        case GGMLType::F16:  return "F16";
        case GGMLType::Q4_0: return "Q4_0";
        case GGMLType::Q4_1: return "Q4_1";
        case GGMLType::Q5_0: return "Q5_0";
        case GGMLType::Q5_1: return "Q5_1";
        case GGMLType::Q8_0: return "Q8_0";
        case GGMLType::Q8_1: return "Q8_1";
        case GGMLType::I8:   return "I8";
        case GGMLType::I16:  return "I16";
        case GGMLType::I32:  return "I32";
        case GGMLType::I64:  return "I64";
        case GGMLType::F64:  return "F64";
        case GGMLType::BF16: return "BF16";
    }
    return "UNKNOWN";
}

std::size_t ggml_type_byte_size(GGMLType type, std::uint64_t num_elements) {
    switch (type) {
        case GGMLType::F32:
        case GGMLType::I32:  return static_cast<std::size_t>(num_elements) * 4;
        case GGMLType::F16:
        case GGMLType::BF16:
        case GGMLType::I16:  return static_cast<std::size_t>(num_elements) * 2;
        case GGMLType::I8:   return static_cast<std::size_t>(num_elements);
        case GGMLType::I64:
        case GGMLType::F64:  return static_cast<std::size_t>(num_elements) * 8;
        // Block-quantized formats (32 elements per block)
        case GGMLType::Q4_0: return static_cast<std::size_t>((num_elements + 31) / 32) * 18;
        case GGMLType::Q4_1: return static_cast<std::size_t>((num_elements + 31) / 32) * 20;
        case GGMLType::Q5_0: return static_cast<std::size_t>((num_elements + 31) / 32) * 22;
        case GGMLType::Q5_1: return static_cast<std::size_t>((num_elements + 31) / 32) * 24;
        case GGMLType::Q8_0: return static_cast<std::size_t>((num_elements + 31) / 32) * 34;
        case GGMLType::Q8_1: return static_cast<std::size_t>((num_elements + 31) / 32) * 36;
    }
    throw std::runtime_error("ggml_type_byte_size: unsupported GGMLType");
}

std::uint64_t GGUFValue::as_u64() const {
    if (auto p = std::get_if<std::uint64_t>(&data)) return *p;
    if (auto p = std::get_if<std::uint32_t>(&data)) return *p;
    if (auto p = std::get_if<std::uint16_t>(&data)) return *p;
    if (auto p = std::get_if<std::uint8_t>(&data))  return *p;
    if (auto p = std::get_if<std::int64_t>(&data))  return static_cast<std::uint64_t>(*p);
    if (auto p = std::get_if<std::int32_t>(&data))  return static_cast<std::uint64_t>(*p);
    throw std::runtime_error("GGUFValue: value is not an unsigned integer");
}

std::int64_t GGUFValue::as_i64() const {
    if (auto p = std::get_if<std::int64_t>(&data))  return *p;
    if (auto p = std::get_if<std::int32_t>(&data))  return *p;
    if (auto p = std::get_if<std::int16_t>(&data))  return *p;
    if (auto p = std::get_if<std::int8_t>(&data))   return *p;
    if (auto p = std::get_if<std::uint32_t>(&data)) return static_cast<std::int64_t>(*p);
    if (auto p = std::get_if<std::uint64_t>(&data)) return static_cast<std::int64_t>(*p);
    throw std::runtime_error("GGUFValue: value is not a signed integer");
}

double GGUFValue::as_f64() const {
    if (auto p = std::get_if<double>(&data)) return *p;
    if (auto p = std::get_if<float>(&data))  return static_cast<double>(*p);
    return static_cast<double>(as_i64());
}

bool GGUFValue::as_bool() const {
    if (auto p = std::get_if<bool>(&data)) return *p;
    throw std::runtime_error("GGUFValue: value is not a bool");
}

std::string_view GGUFValue::as_string() const {
    if (auto p = std::get_if<std::string>(&data)) return *p;
    throw std::runtime_error("GGUFValue: value is not a string");
}

const std::vector<std::string>& GGUFValue::as_string_array() const {
    if (auto p = std::get_if<std::vector<std::string>>(&data)) return *p;
    throw std::runtime_error("GGUFValue: value is not a string array");
}

const std::vector<std::int32_t>& GGUFValue::as_i32_array() const {
    if (auto p = std::get_if<std::vector<std::int32_t>>(&data)) return *p;
    throw std::runtime_error("GGUFValue: value is not an int32 array");
}

const std::vector<float>& GGUFValue::as_f32_array() const {
    if (auto p = std::get_if<std::vector<float>>(&data)) return *p;
    throw std::runtime_error("GGUFValue: value is not a float32 array");
}

std::uint64_t GGUFTensorInfo::numel() const noexcept {
    if (dims.empty()) return 0;
    std::uint64_t n = 1;
    for (std::uint64_t d : dims) n *= d;
    return n;
}

GGUFFile::GGUFFile(const std::string& path)
    : mapped_(path), raw_bytes_(mapped_.bytes()) {
    parse(raw_bytes_);
}

GGUFFile::GGUFFile(std::span<const std::byte> bytes)
    : raw_bytes_(bytes) {
    parse(raw_bytes_);
}

void GGUFFile::parse(std::span<const std::byte> bytes) {
    ByteReader r(bytes);
    const std::uint32_t magic = r.read_le<std::uint32_t>();
    if (magic != kMagic) {
        throw std::runtime_error("GGUF parse error: invalid magic bytes (expected 'GGUF')");
    }

    version_ = r.read_le<std::uint32_t>();
    if (version_ != 2 && version_ != 3) {
        throw std::runtime_error(
            "GGUF parse error: unsupported GGUF version " + std::to_string(version_));
    }

    const std::uint64_t tensor_count = r.read_le<std::uint64_t>();
    const std::uint64_t kv_count = r.read_le<std::uint64_t>();

    metadata_.reserve(static_cast<std::size_t>(kv_count));
    for (std::uint64_t i = 0; i < kv_count; ++i) {
        std::string key = r.read_string();
        const auto vtype = static_cast<GGUFValueType>(r.read_le<std::uint32_t>());
        metadata_.emplace(std::move(key), read_gguf_value(r, vtype));
    }

    if (const auto* align_val = find_meta("general.alignment")) {
        alignment_ = align_val->as_u64();
        if (alignment_ == 0) alignment_ = 32;
    }

    tensors_.reserve(static_cast<std::size_t>(tensor_count));
    tensor_index_.reserve(static_cast<std::size_t>(tensor_count));
    for (std::uint64_t i = 0; i < tensor_count; ++i) {
        GGUFTensorInfo info;
        info.name = r.read_string();
        const std::uint32_t n_dims = r.read_le<std::uint32_t>();
        info.dims.reserve(n_dims);
        for (std::uint32_t d = 0; d < n_dims; ++d) {
            info.dims.push_back(r.read_le<std::uint64_t>());
        }
        info.type = static_cast<GGMLType>(r.read_le<std::uint32_t>());
        info.offset = r.read_le<std::uint64_t>();

        tensor_index_.emplace(info.name, tensors_.size());
        tensors_.push_back(std::move(info));
    }

    data_offset_ = align_up(static_cast<std::uint64_t>(r.pos()), alignment_);
    if (data_offset_ > bytes.size()) {
        throw std::runtime_error("GGUF parse error: tensor data offset exceeds file size");
    }

    for (auto& t : tensors_) {
        const std::uint64_t abs_off = data_offset_ + t.offset;
        const std::size_t nbytes = ggml_type_byte_size(t.type, t.numel());
        if (abs_off > bytes.size() || nbytes > bytes.size() - abs_off) {
            throw std::runtime_error(
                "GGUF parse error: tensor '" + t.name + "' extends past end of file");
        }
        t.data = bytes.subspan(static_cast<std::size_t>(abs_off), nbytes);
    }
}

bool GGUFFile::has_meta(const std::string& key) const noexcept {
    return metadata_.contains(key);
}

const GGUFValue* GGUFFile::find_meta(const std::string& key) const noexcept {
    auto it = metadata_.find(key);
    return it == metadata_.end() ? nullptr : &it->second;
}

const GGUFValue& GGUFFile::meta(const std::string& key) const {
    const auto* v = find_meta(key);
    if (!v) {
        throw std::runtime_error("GGUF: missing required metadata key '" + key + "'");
    }
    return *v;
}

bool GGUFFile::has_tensor(const std::string& name) const noexcept {
    return tensor_index_.contains(name);
}

const GGUFTensorInfo* GGUFFile::find_tensor(const std::string& name) const noexcept {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

const GGUFTensorInfo& GGUFFile::tensor(const std::string& name) const {
    const auto* t = find_tensor(name);
    if (!t) {
        throw std::runtime_error("GGUF: missing required tensor '" + name + "'");
    }
    return *t;
}

void GGUFFile::print_summary(std::size_t max_tensors) const {
    std::cout << "=== GGUF Summary ===\n"
              << "Version:      v" << version_ << "\n"
              << "File size:    " << std::fixed << std::setprecision(2)
              << (static_cast<double>(file_size()) / (1024.0 * 1024.0)) << " MiB\n"
              << "Alignment:    " << alignment_ << " bytes\n"
              << "Data offset:  " << data_offset_ << " bytes\n"
              << "Metadata KVs: " << metadata_.size() << "\n"
              << "Tensors:      " << tensors_.size() << "\n";

    if (const auto* arch = find_meta("general.architecture")) {
        std::cout << "Architecture: " << arch->as_string() << "\n";
    }
    if (const auto* name = find_meta("general.name")) {
        std::cout << "Model name:   " << name->as_string() << "\n";
    }

    const std::size_t limit = std::min(max_tensors, tensors_.size());
    std::cout << "\nTensors (showing " << limit << "/" << tensors_.size() << "):\n";
    for (std::size_t i = 0; i < limit; ++i) {
        const auto& t = tensors_[i];
        std::cout << "  " << std::left << std::setw(36) << t.name
                  << std::setw(6) << ggml_type_name(t.type) << " [";
        for (std::size_t d = 0; d < t.dims.size(); ++d) {
            if (d > 0) std::cout << ", ";
            std::cout << t.dims[d];
        }
        std::cout << "] (" << t.data.size() << " B)\n";
    }
}

} // namespace infer
