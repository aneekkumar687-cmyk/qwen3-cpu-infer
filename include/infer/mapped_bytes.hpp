#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <cerrno>
#  include <cstring>
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

namespace infer {

/// Cross-platform read-only memory-mapped file abstraction (RAII).
/// Maps model weight files directly into virtual address space so the OS
/// demand-pages tensors on access without copying gigabytes into userspace RAM.
class MappedFile {
public:
    MappedFile() = default;

    explicit MappedFile(const std::string& path) {
#if defined(_WIN32)
        HANDLE file = CreateFileA(
            path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("MappedFile: failed to open '" + path + "'");
        }
        LARGE_INTEGER file_size{};
        if (!GetFileSizeEx(file, &file_size)) {
            CloseHandle(file);
            throw std::runtime_error("MappedFile: GetFileSizeEx failed for '" + path + "'");
        }
        size_ = static_cast<std::size_t>(file_size.QuadPart);
        if (size_ == 0) {
            CloseHandle(file);
            throw std::runtime_error("MappedFile: file is empty '" + path + "'");
        }
        HANDLE mapping = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping) {
            CloseHandle(file);
            throw std::runtime_error("MappedFile: CreateFileMappingA failed for '" + path + "'");
        }
        void* view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
        if (!view) {
            CloseHandle(mapping);
            CloseHandle(file);
            throw std::runtime_error("MappedFile: MapViewOfFile failed for '" + path + "'");
        }
        file_handle_ = file;
        mapping_handle_ = mapping;
        data_ = MappedPtr(static_cast<const std::byte*>(view), Deleter{size_});
#else
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error(
                "MappedFile: failed to open '" + path + "': " + std::strerror(errno));
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            const int err = errno;
            ::close(fd);
            throw std::runtime_error(
                "MappedFile: fstat failed for '" + path + "': " + std::strerror(err));
        }
        size_ = static_cast<std::size_t>(st.st_size);
        if (size_ == 0) {
            ::close(fd);
            throw std::runtime_error("MappedFile: file is empty '" + path + "'");
        }
        void* ptr = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        const int err = errno;
        // Kernel retains the mapping even after fd is closed.
        ::close(fd);
        if (ptr == MAP_FAILED) {
            throw std::runtime_error(
                "MappedFile: mmap failed for '" + path + "': " + std::strerror(err));
        }
        data_ = MappedPtr(static_cast<const std::byte*>(ptr), Deleter{size_});
#endif
    }

    ~MappedFile() { reset(); }

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    MappedFile(MappedFile&& other) noexcept
        : data_(std::move(other.data_)),
          size_(std::exchange(other.size_, 0))
#if defined(_WIN32)
          , file_handle_(std::exchange(other.file_handle_, nullptr))
          , mapping_handle_(std::exchange(other.mapping_handle_, nullptr))
#endif
    {}

    MappedFile& operator=(MappedFile&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = std::move(other.data_);
            size_ = std::exchange(other.size_, 0);
#if defined(_WIN32)
            file_handle_ = std::exchange(other.file_handle_, nullptr);
            mapping_handle_ = std::exchange(other.mapping_handle_, nullptr);
#endif
        }
        return *this;
    }

    void reset() noexcept {
        data_.reset();
        size_ = 0;
#if defined(_WIN32)
        if (mapping_handle_) {
            CloseHandle(mapping_handle_);
            mapping_handle_ = nullptr;
        }
        if (file_handle_) {
            CloseHandle(file_handle_);
            file_handle_ = nullptr;
        }
#endif
    }

    [[nodiscard]] const std::byte* data() const noexcept { return data_.get(); }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept {
        return {data_.get(), size_};
    }

private:
    struct Deleter {
        std::size_t size = 0;
        void operator()(const std::byte* ptr) const noexcept {
            if (!ptr) return;
#if defined(_WIN32)
            UnmapViewOfFile(ptr);
#else
            ::munmap(const_cast<std::byte*>(ptr), size);
#endif
        }
    };

    using MappedPtr = std::unique_ptr<const std::byte, Deleter>;
    MappedPtr data_{nullptr, Deleter{0}};
    std::size_t size_ = 0;
#if defined(_WIN32)
    HANDLE file_handle_ = nullptr;
    HANDLE mapping_handle_ = nullptr;
#endif
};

} // namespace infer
