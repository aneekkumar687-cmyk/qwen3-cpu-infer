#pragma once

#include "infer/mapped_bytes.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace infer {

/// Subset of GGML tensor element types relevant to GGUF parsing and CPU inference.
enum class GGMLType : std::uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    BF16 = 30,
};

[[nodiscard]] const char* ggml_type_name(GGMLType type) noexcept;
[[nodiscard]] std::size_t ggml_type_byte_size(GGMLType type, std::uint64_t num_elements);

/// GGUF metadata value type tags (per GGUF v2/v3 specification).
enum class GGUFValueType : std::uint32_t {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12,
};

struct GGUFValue {
    using Storage = std::variant<
        std::uint8_t, std::int8_t, std::uint16_t, std::int16_t,
        std::uint32_t, std::int32_t, float, bool,
        std::string,
        std::uint64_t, std::int64_t, double,
        std::vector<std::string>,
        std::vector<std::int32_t>,
        std::vector<std::uint32_t>,
        std::vector<float>,
        std::vector<std::uint64_t>,
        std::vector<std::int64_t>>;

    GGUFValueType type = GGUFValueType::UINT32;
    Storage data{};

    [[nodiscard]] std::uint64_t as_u64() const;
    [[nodiscard]] std::int64_t as_i64() const;
    [[nodiscard]] double as_f64() const;
    [[nodiscard]] bool as_bool() const;
    [[nodiscard]] std::string_view as_string() const;
    [[nodiscard]] const std::vector<std::string>& as_string_array() const;
    [[nodiscard]] const std::vector<std::int32_t>& as_i32_array() const;
    [[nodiscard]] const std::vector<float>& as_f32_array() const;
};

struct GGUFTensorInfo {
    std::string name;
    std::vector<std::uint64_t> dims; // GGUF order: dims[0] is innermost (columns)
    GGMLType type = GGMLType::F32;
    std::uint64_t offset = 0;        // Relative to start of tensor data section
    std::span<const std::byte> data; // Zero-copy view into MappedFile or buffer

    [[nodiscard]] std::uint64_t numel() const noexcept;
};

/// Zero-copy parser for GGUF v2 and v3 binary model files.
class GGUFFile {
public:
    static constexpr std::uint32_t kMagic = 0x46554747u; // "GGUF" little-endian

    explicit GGUFFile(const std::string& path);
    explicit GGUFFile(std::span<const std::byte> bytes);

    [[nodiscard]] std::uint32_t version() const noexcept { return version_; }
    [[nodiscard]] std::uint64_t alignment() const noexcept { return alignment_; }
    [[nodiscard]] std::uint64_t data_offset() const noexcept { return data_offset_; }
    [[nodiscard]] std::uint64_t file_size() const noexcept { return raw_bytes_.size(); }

    [[nodiscard]] bool has_meta(const std::string& key) const noexcept;
    [[nodiscard]] const GGUFValue& meta(const std::string& key) const;
    [[nodiscard]] const GGUFValue* find_meta(const std::string& key) const noexcept;
    [[nodiscard]] const std::unordered_map<std::string, GGUFValue>& metadata() const noexcept {
        return metadata_;
    }

    [[nodiscard]] bool has_tensor(const std::string& name) const noexcept;
    [[nodiscard]] const GGUFTensorInfo& tensor(const std::string& name) const;
    [[nodiscard]] const GGUFTensorInfo* find_tensor(const std::string& name) const noexcept;
    [[nodiscard]] const std::vector<GGUFTensorInfo>& tensors() const noexcept {
        return tensors_;
    }

    void print_summary(std::size_t max_tensors = 32) const;

private:
    void parse(std::span<const std::byte> bytes);

    MappedFile mapped_;
    std::span<const std::byte> raw_bytes_{};
    std::uint32_t version_ = 0;
    std::uint64_t alignment_ = 32;
    std::uint64_t data_offset_ = 0;
    std::unordered_map<std::string, GGUFValue> metadata_;
    std::vector<GGUFTensorInfo> tensors_;
    std::unordered_map<std::string, std::size_t> tensor_index_;
};

} // namespace infer
