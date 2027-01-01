// The probe's opt-in full verification (benchmarks/probe_verify.hpp): a clean stream reports no mismatch and the exact counts; one flipped byte, a dropped, a
// duplicated and a reordered message are all detected; the default record carries no verify field. No communicator, no fabric.
#include "../benchmarks/probe_verify.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

using probe::FullVerify;
using probe::VerifyCounters;

namespace
{

int g_failed = 0;
#define CHECK(cond)                                                          \
    do                                                                       \
    {                                                                        \
        if (!(cond))                                                         \
        {                                                                    \
            std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); \
            ++g_failed;                                                      \
        }                                                                    \
    } while (0)

// The sender side of one stream: `batches` batches of `window` messages; the wire is the list of messages in send order.
std::vector<std::vector<std::uint8_t>> make_wire(const FullVerify &fv, std::size_t window, std::uint64_t batches)
{
    std::vector<std::vector<std::uint8_t>> bufs(window, std::vector<std::uint8_t>(fv.bytes())), wire;
    for (std::size_t k = 0; k < window; ++k) fv.fill(bufs[k].data(), FullVerify::seq_of(0, k, window));
    for (std::uint64_t b = 0; b < batches; ++b)
        for (std::size_t k = 0; k < window; ++k)
        {
            fv.stamp(bufs[k].data(), FullVerify::seq_of(b, k, window)); // a real send reads the buffer; the wire gets a copy
            wire.push_back(bufs[k]);
        }
    return wire;
}

// The receiver side: message i of the wire is expected to be message i of the stream.
VerifyCounters receive(const FullVerify &fv, const std::vector<std::vector<std::uint8_t>> &wire, std::size_t window)
{
    VerifyCounters c;
    for (std::size_t i = 0; i < wire.size(); ++i) fv.check(wire[i].data(), FullVerify::seq_of(i / window, i % window, window), c, "msg");
    return c;
}

void test_clean(std::size_t bytes, std::size_t window, std::uint64_t batches)
{
    FullVerify fv(bytes);
    const auto wire = make_wire(fv, window, batches);
    const VerifyCounters c = receive(fv, wire, window);
    CHECK(c.mismatches == 0 && c.msgs == window * batches && c.bytes == window * batches * bytes);
}

void test_faults(std::size_t bytes, std::size_t window)
{
    FullVerify fv(bytes);
    const auto clean = make_wire(fv, window, 3);
    const std::size_t n = clean.size();
    {
        for (std::size_t off : {bytes / 2, std::size_t{0}, bytes - 1})
        {
            auto x = clean;
            x[5][off] ^= 0x01;
            const VerifyCounters c = receive(fv, x, window);
            CHECK(c.mismatches == 1);
        }
    }
    {
        auto w = clean; // one dropped message: every later message is out of sequence
        w.erase(w.begin() + 4);
        const VerifyCounters c = receive(fv, w, window);
        CHECK(c.mismatches == n - 1 - 4);
    }
    {
        auto w = clean; // one duplicated message
        w.insert(w.begin() + 4, w[3]);
        const VerifyCounters c = receive(fv, w, window);
        CHECK(c.mismatches >= 1 && c.msgs == n + 1);
    }
    {
        auto w = clean; // one reordered pair
        std::swap(w[6], w[7]);
        const VerifyCounters c = receive(fv, w, window);
        CHECK(c.mismatches == 2);
    }
    {
        auto w = clean; // a stale buffer: right pattern and right leading stamp, wrong trailing stamp
        w[9][bytes - 1] ^= 0x80;
        CHECK(receive(fv, w, window).mismatches == 1);
    }
    {
        auto w = clean; // the right content of the wrong pattern slot (windows that are not a multiple of K keep the stride rule)
        w[2] = clean[1];
        CHECK(receive(fv, w, window).mismatches == 1);
    }
}

void test_record_fields()
{
    VerifyCounters c;
    c.msgs = 12;
    c.bytes = 3456;
    c.mismatches = 0;
    CHECK(probe::verify_json(false, c).empty()); // off: nothing is added, whatever the counters
    CHECK(probe::verify_json(true, c) == ",\"verify_all\":1,\"verified_msgs\":12,\"verified_bytes\":3456,\"verify_mismatch\":0");
}

void test_tiny_and_patterns()
{
    for (std::size_t bytes : {std::size_t{1}, std::size_t{8}, std::size_t{16}, std::size_t{17}, std::size_t{33}}) test_clean(bytes, 5, 3);
    FullVerify fv(4096);
    CHECK(fv.pattern(0) != fv.pattern(1) && fv.pattern(0) == fv.pattern(8)); // K distinct, cycled by sequence mod K
    FullVerify other(8192);
    CHECK(fv.pattern(0).size() == 4096 && !std::equal(fv.pattern(0).begin(), fv.pattern(0).end(), other.pattern(0).begin())); // seeded by the size
    FullVerify again(4096);
    CHECK(again.pattern(3) == fv.pattern(3)); // deterministic: both ranks build the same patterns
    // The stride is a multiple of K, so a message's pattern slot is its position in the batch mod K.
    CHECK(FullVerify::seq_of(2, 0, 5) == 16 && FullVerify::seq_of(2, 3, 5) % probe::kVerifyPatterns == 3);
}

// A receive buffer is poisoned before its receive is posted. Poison differs from every pattern at every offset, so a frame that is never written fails.
void test_poison()
{
    for (std::size_t bytes : {std::size_t{4096}, std::size_t{65536}, std::size_t{1} << 20})
    {
        FullVerify fv(bytes);
        bool differs = true;
        for (std::uint64_t q = 0; q < probe::kVerifyPatterns; ++q)
            for (std::size_t j = 0; j < bytes; ++j) differs = differs && fv.poison_bytes()[j] != fv.pattern(q)[j];
        CHECK(differs);
    }
    const std::size_t bytes = 65536, window = 4, frame = 4096;
    FullVerify fv(bytes);
    const auto wire = make_wire(fv, window, 3);
    std::vector<std::uint8_t> rx(bytes);
    // A receive whose last 4 KiB frame is never written: everything else arrived, the tail stays poison.
    fv.poison(rx.data());
    std::copy(wire[5].begin(), wire[5].end() - frame, rx.begin());
    VerifyCounters c;
    CHECK(!fv.check(rx.data(), FullVerify::seq_of(1, 1, window), c, "last frame") && c.mismatches == 1);
    // A middle frame, and the first frame, never written.
    for (std::size_t skip : {std::size_t{0}, std::size_t{7}})
    {
        fv.poison(rx.data());
        for (std::size_t f = 0; f < bytes / frame; ++f)
            if (f != skip) std::copy(wire[5].begin() + f * frame, wire[5].begin() + (f + 1) * frame, rx.begin() + f * frame);
        VerifyCounters d;
        CHECK(!fv.check(rx.data(), FullVerify::seq_of(1, 1, window), d, "frame") && d.mismatches == 1);
    }
    // The previous batch's valid content with the new stamps but one missing write: without poison the buffer of slot 1 held batch 0's identical middle
    // (nothing detects the missing frame, the control); with poison the unwritten frame is poison, and detected. A fully written message passes.
    rx = wire[1];                                      // batch 0, slot 1
    fv.stamp(rx.data(), FullVerify::seq_of(1, 1, window)); // only the stamps are new
    VerifyCounters ctl;
    CHECK(fv.check(rx.data(), FullVerify::seq_of(1, 1, window), ctl)); // the weakness the poison closes
    fv.poison(rx.data());
    std::copy(wire[5].begin(), wire[5].begin() + 3 * frame, rx.begin());
    std::copy(wire[5].begin() + 4 * frame, wire[5].end(), rx.begin() + 4 * frame); // frame 3 missing
    VerifyCounters miss;
    CHECK(!fv.check(rx.data(), FullVerify::seq_of(1, 1, window), miss) && miss.mismatches == 1);
    fv.poison(rx.data());
    rx = wire[5];
    VerifyCounters ok;
    CHECK(fv.check(rx.data(), FullVerify::seq_of(1, 1, window), ok) && ok.mismatches == 0);
}

// Cost of the receiver's check per MiB on this machine (printed; no threshold).
void report_cost()
{
    const std::size_t bytes = 1 << 20;
    FullVerify fv(bytes);
    const auto wire = make_wire(fv, 16, 2);
    VerifyCounters c;
    const int rounds = 20;
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < rounds; ++r)
        for (std::size_t i = 0; i < wire.size(); ++i) fv.check(wire[i].data(), FullVerify::seq_of(i / 16, i % 16, 16), c);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    CHECK(c.mismatches == 0);
    std::printf("receiver check: %.1f us per MiB (%.2f GiB/s)\n", us / static_cast<double>(c.msgs), static_cast<double>(c.bytes) / (us * 1e-6) / (1024.0 * 1024.0 * 1024.0));
}

} // namespace

int main()
{
    test_tiny_and_patterns();
    for (std::size_t bytes : {std::size_t{4096}, std::size_t{65536}, std::size_t{1} << 20}) test_clean(bytes, 16, 3);
    test_clean(32u << 20, 2, 2); // 32 MiB messages
    test_clean(4096, 5, 4);      // a window that is not a multiple of 8
    for (std::size_t bytes : {std::size_t{4096}, std::size_t{65536}, std::size_t{1} << 20}) test_faults(bytes, 4);
    test_faults(4096, 5);
    test_record_fields();
    test_poison();
    report_cost();
    std::printf("%s (%d failed checks)\n", g_failed ? "FAIL" : "PASS", g_failed);
    return g_failed ? 1 : 0;
}
