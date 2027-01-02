#pragma once

// Opt-in full payload verification of the benchmark probe (BOLTCCL_BENCH_VERIFY_ALL=1), used by the stream and duplex-stream points.
//
// Sender: K = 8 distinct pseudo-random pattern buffers per message size are generated once, before the timed loop. A message buffer starts as a copy of
// pattern[position mod K]; per message only an 8-byte sequence number is stamped into its first and its last 8 bytes (no per-message fill). Receiver: after a
// message completed, both stamps must equal the expected sequence number (a lost, duplicated or reordered message mismatches) and the middle must equal the
// pattern (seq mod K). Sequence numbers advance by a stride that is a multiple of K per batch, so seq mod K is the position in the batch mod K.
//
// Host memory only; portable C++17 (no platform calls).

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace probe
{

inline constexpr std::size_t kVerifyPatterns = 8;
inline constexpr std::uint64_t kVerifySeed = 0x7bcc1c0de5eedULL;

struct VerifyCounters
{
    std::uint64_t msgs = 0, bytes = 0, mismatches = 0;
    std::string first; // description of the first mismatch
};

class FullVerify
{
public:
    explicit FullVerify(std::size_t bytes) : bytes_(bytes)
    {
        for (std::size_t i = 0; i < kVerifyPatterns; ++i)
        {
            std::vector<std::uint8_t> &p = pattern_[i];
            p.resize(bytes);
            std::uint64_t s = kVerifySeed ^ (static_cast<std::uint64_t>(bytes) * 0x9e3779b97f4a7c15ULL) ^ (static_cast<std::uint64_t>(i + 1) * 0xbf58476d1ce4e5b9ULL);
            std::size_t j = 0;
            while (j < bytes)
            {
                s += 0x9e3779b97f4a7c15ULL; // splitmix64
                std::uint64_t z = s;
                z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                z ^= z >> 31;
                for (int b = 0; b < 8 && j < bytes; ++b, ++j) p[j] = static_cast<std::uint8_t>(z >> (8 * b));
            }
        }
        // Poison: at every offset a byte value that none of the K patterns has there, so a receive buffer filled with it can never pass for any message.
        poison_.resize(bytes);
        for (std::size_t j = 0; j < bytes; ++j)
        {
            bool used[256] = {};
            for (std::size_t i = 0; i < kVerifyPatterns; ++i) used[pattern_[i][j]] = true;
            unsigned v = 0xa5;
            while (used[v]) v = (v + 1) & 0xff;
            poison_[j] = static_cast<std::uint8_t>(v);
        }
    }

    std::size_t bytes() const { return bytes_; }
    const std::vector<std::uint8_t> &pattern(std::uint64_t seq) const { return pattern_[seq % kVerifyPatterns]; }

    // Sequence number of message `k` of batch `batch` for a window: the stride is the window rounded up to a multiple of K.
    static std::uint64_t seq_of(std::uint64_t batch, std::size_t k, std::size_t window)
    {
        const std::uint64_t stride = (window + kVerifyPatterns - 1) / kVerifyPatterns * kVerifyPatterns;
        return batch * stride + k;
    }

    // The message buffer's initial content: pattern[seq mod K] (stamp afterwards).
    void fill(std::uint8_t *msg, std::uint64_t seq) const { std::memcpy(msg, pattern(seq).data(), bytes_); }

    // Stamps `seq` (little endian) into the first and the last 8 bytes (up to the message length for tiny messages).
    void stamp(std::uint8_t *msg, std::uint64_t seq) const
    {
        const std::size_t n = bytes_ < 8 ? bytes_ : 8;
        for (std::size_t i = 0; i < n; ++i) msg[i] = static_cast<std::uint8_t>(seq >> (8 * i));
        for (std::size_t i = 0; i < n; ++i) msg[bytes_ - n + i] = static_cast<std::uint8_t>(seq >> (8 * i));
    }

    // Fills a receive buffer with the poison before its receive is posted: a frame that is never written stays poison and fails the check, even where the
    // buffer held the previous batch's (identical) content.
    void poison(std::uint8_t *msg) const { std::memcpy(msg, poison_.data(), bytes_); }
    const std::vector<std::uint8_t> &poison_bytes() const { return poison_; }

    // True if the message is exactly the expected one; updates the counters (one mismatch at most per message).
    bool check(const std::uint8_t *msg, std::uint64_t expected_seq, VerifyCounters &c, const char *what = "") const
    {
        ++c.msgs;
        c.bytes += bytes_;
        const char *why = nullptr;
        std::uint64_t got = 0;
        if (bytes_ <= 16)
        {
            std::vector<std::uint8_t> want(pattern(expected_seq));
            stamp(want.data(), expected_seq);
            if (bytes_ != 0 && std::memcmp(msg, want.data(), bytes_) != 0) why = "content";
        }
        else
        {
            for (std::size_t i = 0; i < 8; ++i) got |= static_cast<std::uint64_t>(msg[i]) << (8 * i);
            std::uint64_t tail = 0;
            for (std::size_t i = 0; i < 8; ++i) tail |= static_cast<std::uint64_t>(msg[bytes_ - 8 + i]) << (8 * i);
            if (got != expected_seq) why = "leading sequence number";
            else if (tail != expected_seq) why = "trailing sequence number";
            else if (std::memcmp(msg + 8, pattern(expected_seq).data() + 8, bytes_ - 16) != 0) why = "payload";
        }
        if (why == nullptr) return true;
        if (c.mismatches++ == 0)
            c.first = std::string(what) + " of " + std::to_string(bytes_) + " bytes: " + why + " (expected sequence " + std::to_string(expected_seq) + (bytes_ > 16 ? ", got " + std::to_string(got) : "") + ")";
        return false;
    }

private:
    std::size_t bytes_;
    std::vector<std::uint8_t> pattern_[kVerifyPatterns];
    std::vector<std::uint8_t> poison_;
};

// The extra fields of a point record; empty when the mode is off, so the default record is unchanged.
inline std::string verify_json(bool on, const VerifyCounters &c)
{
    if (!on) return {};
    return ",\"verify_all\":1,\"verified_msgs\":" + std::to_string(c.msgs) + ",\"verified_bytes\":" + std::to_string(c.bytes) + ",\"verify_mismatch\":" + std::to_string(c.mismatches);
}

} // namespace probe
