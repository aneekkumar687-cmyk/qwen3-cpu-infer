#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string_view>

namespace infer {

enum class OpKind : std::size_t {
    Embedding = 0,
    RMSNorm,
    MatMulQKV,
    QKNorm,
    RoPE,
    Attention,
    MatMulO,
    MatMulFFN,
    SwiGLU,
    LMHead,
    Count
};

[[nodiscard]] constexpr std::string_view op_kind_name(OpKind op) noexcept {
    switch (op) {
        case OpKind::Embedding: return "embedding";
        case OpKind::RMSNorm:   return "rmsnorm";
        case OpKind::MatMulQKV: return "matmul_qkv";
        case OpKind::QKNorm:    return "qk_norm";
        case OpKind::RoPE:      return "rope";
        case OpKind::Attention: return "attention";
        case OpKind::MatMulO:   return "matmul_o";
        case OpKind::MatMulFFN: return "matmul_ffn";
        case OpKind::SwiGLU:    return "swiglu";
        case OpKind::LMHead:    return "lm_head";
        case OpKind::Count:     return "unknown";
    }
    return "unknown";
}

/// Lightweight per-operator wall-clock profiler with zero heap allocation on the hot path.
class Profiler {
public:
    struct Entry {
        std::uint64_t total_ns = 0;
        std::uint64_t calls = 0;
    };

    class ScopedTimer {
    public:
        ScopedTimer(Profiler* profiler, OpKind op) noexcept
            : profiler_(profiler), op_(op) {
            if (profiler_ && profiler_->enabled_) {
                start_ = std::chrono::steady_clock::now();
            }
        }

        ~ScopedTimer() noexcept {
            if (profiler_ && profiler_->enabled_) {
                const auto end = std::chrono::steady_clock::now();
                const auto ns = static_cast<std::uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(end - start_).count());
                profiler_->record(op_, ns);
            }
        }

        ScopedTimer(const ScopedTimer&) = delete;
        ScopedTimer& operator=(const ScopedTimer&) = delete;

    private:
        Profiler* profiler_;
        OpKind op_;
        std::chrono::steady_clock::time_point start_{};
    };

    explicit Profiler(bool enabled = false) noexcept : enabled_(enabled) {}

    void set_enabled(bool enabled) noexcept { enabled_ = enabled; }
    [[nodiscard]] bool enabled() const noexcept { return enabled_; }

    void reset() noexcept {
        entries_.fill(Entry{});
    }

    void record(OpKind op, std::uint64_t ns) noexcept {
        auto& e = entries_[static_cast<std::size_t>(op)];
        e.total_ns += ns;
        ++e.calls;
    }

    [[nodiscard]] ScopedTimer scope(OpKind op) noexcept {
        return ScopedTimer(this, op);
    }

    [[nodiscard]] const Entry& entry(OpKind op) const noexcept {
        return entries_[static_cast<std::size_t>(op)];
    }

    [[nodiscard]] double total_ms() const noexcept {
        std::uint64_t sum = 0;
        for (const auto& e : entries_) sum += e.total_ns;
        return static_cast<double>(sum) / 1e6;
    }

    void print_report(std::ostream& os = std::cout) const {
        std::uint64_t sum_ns = 0;
        for (const auto& e : entries_) sum_ns += e.total_ns;
        if (sum_ns == 0) {
            os << "Profiler: no samples recorded.\n";
            return;
        }

        os << "\n=== Per-Operator Profile ===\n";
        os << std::left << std::setw(14) << "Operator"
           << std::right << std::setw(12) << "Total (ms)"
           << std::setw(10) << "Share (%)"
           << std::setw(10) << "Calls"
           << std::setw(12) << "Avg (us)" << "\n";
        os << std::string(58, '-') << "\n";

        for (std::size_t i = 0; i < static_cast<std::size_t>(OpKind::Count); ++i) {
            const auto& e = entries_[i];
            if (e.calls == 0) continue;
            const double ms = static_cast<double>(e.total_ns) / 1e6;
            const double pct = 100.0 * static_cast<double>(e.total_ns) / static_cast<double>(sum_ns);
            const double avg_us = static_cast<double>(e.total_ns) / (1e3 * static_cast<double>(e.calls));
            os << std::left << std::setw(14) << op_kind_name(static_cast<OpKind>(i))
               << std::right << std::fixed
               << std::setw(12) << std::setprecision(2) << ms
               << std::setw(9) << std::setprecision(1) << pct << "%"
               << std::setw(10) << e.calls
               << std::setw(12) << std::setprecision(1) << avg_us << "\n";
        }
        os << std::string(58, '-') << "\n";
        os << std::left << std::setw(14) << "TOTAL"
           << std::right << std::fixed << std::setprecision(2)
           << std::setw(12) << (static_cast<double>(sum_ns) / 1e6) << "\n";
    }

private:
    bool enabled_ = false;
    std::array<Entry, static_cast<std::size_t>(OpKind::Count)> entries_{};
};

} // namespace infer
