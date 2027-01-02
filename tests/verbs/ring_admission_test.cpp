// BCCL-7I receive-ring admission: the decision function, the sysfs reader and the contract constants. No device, no fabric, no thread.
#include "test_support.hpp"

#include "../../src/transport/verbs/ring_admission.hpp"

#include <filesystem>
#include <fstream>
#include <unistd.h>

using namespace verbs_test;

namespace
{

constexpr std::uint32_t kW = 32; // 28 data + 4 control slots

bool admitted(std::uint32_t slot, std::uint32_t window, std::uint32_t ring) { return rx_ring_refusal(slot, window, ring).empty(); }

void test_refusal_matrix()
{
    // 16 KiB, window of 32: needs 4 * 32 + 31 + 1 = 160 descriptors; 159 is one short.
    INV(rx_ring_required(16384, kW) == 160);
    INV(!admitted(16384, kW, 32));
    INV(!admitted(16384, kW, 159));
    INV(admitted(16384, kW, 160));
    INV(admitted(16384, kW, 161));
    INV(!admitted(16384, kW, kRxRingUnknown));
    INV(admitted(16384, kW, kRxRingNotApplicable));
    // 64 KiB and 128 KiB are refused at both validated sizes (they would need 544 and 1056).
    INV(rx_ring_required(65536, kW) == 544 && rx_ring_required(131072, kW) == 1056);
    for (std::uint32_t slot : {65536u, 131072u})
        for (std::uint32_t ring : {32u, 160u, kRxRingUnknown}) INV(!admitted(slot, kW, ring));
    for (std::uint32_t slot : {65536u, 131072u}) INV(admitted(slot, kW, kRxRingNotApplicable));
    // One frame: unchanged on every platform and at every ring state, including a tiny or unknown ring.
    for (std::uint32_t ring : {1u, 32u, 160u, kRxRingUnknown, kRxRingNotApplicable}) INV(admitted(4096, kW, ring));
    // A slot that is not a multiple of a frame rounds up; one frame or less is never checked.
    INV(admitted(4096, kW, kRxRingUnknown) && admitted(2048, kW, kRxRingUnknown));
    INV(rx_frames_per_message(8192) == 2 && rx_frames_per_message(8193) == 3);
    INV(!admitted(8192, kW, 32) && admitted(8192, kW, rx_ring_required(8192, kW)) && !admitted(8192, kW, rx_ring_required(8192, kW) - 1));
}

void test_window_variants()
{
    // Exact boundaries at 16384: required = 4 * W + 31 + 1 (the posted capacity, ring - 1, must hold 4 * W + 31).
    struct Row
    {
        std::uint32_t window, required;
    };
    for (const Row &row : {Row{8, 64}, Row{16, 96}, Row{32, 160}, Row{64, 288}})
    {
        INV(rx_ring_required(16384, row.window) == row.required);
        INV(admitted(16384, row.window, row.required));
        INV(!admitted(16384, row.window, row.required - 1));
        INV(!admitted(16384, row.window, kRxRingUnknown));
        INV(admitted(16384, row.window, kRxRingNotApplicable));
        INV(admitted(4096, row.window, 32));
    }
    // The validated sizes admit windows up to what they hold: 32 holds a window of 0 + R only, 160 holds 32.
    INV(admitted(16384, 32, 160) && !admitted(16384, 33, 160) && !admitted(16384, 64, 160));
}

void test_reason_text()
{
    INV(rx_ring_refusal(16384, 32, 32) == "16384 byte slots need 160 ring descriptors for 32 messages; device has 32");
    INV(rx_ring_refusal(16384, 32, 159) == "16384 byte slots need 160 ring descriptors for 32 messages; device has 159");
    INV(rx_ring_refusal(16384, 32, kRxRingUnknown) == "16384 byte slots need 160 ring descriptors for 32 messages; size not published");
    INV(rx_ring_refusal(65536, 32, 160) == "65536 byte slots need 544 ring descriptors for 32 messages; device has 160");
    INV(rx_ring_refusal(131072, 32, 160) == "131072 byte slots need 1056 ring descriptors for 32 messages; device has 160");
    // The reason travels in the bootstrap record (87 characters): the longest realistic forms fit, so neither rank sees a clipped text.
    for (std::uint32_t slot : {16384u, 65536u, 131072u})
        for (std::uint32_t window : {8u, 32u, 64u, 128u})
            for (std::uint32_t ring : {32u, 160u, 4095u, kRxRingUnknown})
            {
                const std::string t = rx_ring_refusal(slot, window, ring);
                INV(t.size() < 88); // empty (admitted) or a complete text
            }
}

namespace fs = std::filesystem;

struct Root
{
    fs::path dir = fs::temp_directory_path() / ("boltccl_ring_unit_" + std::to_string(::getpid()));
    Root() { fs::create_directories(dir / "dev0"); }
    ~Root()
    {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
    std::uint32_t read(const char *content, const char *device = "dev0")
    {
        const fs::path file = dir / "dev0" / kRxRingAttribute;
        fs::remove(file);
        if (content != nullptr)
        {
            std::ofstream out(file, std::ios::binary);
            out << content;
        }
        return read_rx_ring_descriptors(dir.string(), device);
    }
};

void test_sysfs_reader()
{
    Root r;
    INV(r.read("160\n") == 160);
    INV(r.read("160") == 160);
    INV(r.read("32\r\n") == 32);
    INV(r.read("160 \n\n") == 160);
    INV(r.read("1056\n") == 1056);
    INV(r.read("4000000000\n") == 4000000000u); // large but a number
    INV(r.read(nullptr) == kRxRingUnknown);     // the attribute is missing
    INV(r.read("160\n", "nosuchdev") == kRxRingUnknown);
    INV(r.read("") == kRxRingUnknown);
    INV(r.read("\n") == kRxRingUnknown);
    INV(r.read("garbage\n") == kRxRingUnknown);
    INV(r.read("160 desc\n") == kRxRingUnknown);
    INV(r.read("0x10\n") == kRxRingUnknown);
    INV(r.read("-1\n") == kRxRingUnknown);
    INV(r.read("+160\n") == kRxRingUnknown);
    INV(r.read("1 60\n") == kRxRingUnknown);
    INV(r.read("0\n") == kRxRingUnknown); // zero is never a size
    INV(r.read("0000\n") == kRxRingUnknown);
    INV(r.read("4294967294\n") == kRxRingUnknown); // would collide with the UNKNOWN value
    INV(r.read("4294967295\n") == kRxRingUnknown); // would collide with NOT_APPLICABLE
    INV(r.read("99999999999\n") == kRxRingUnknown);
    INV(r.read(std::string(5000, '1').c_str()) == kRxRingUnknown);
    // A name that leaves the root is not looked up; the root itself may be missing.
    INV(read_rx_ring_descriptors(r.dir.string(), "../dev0") == kRxRingUnknown);
    INV(read_rx_ring_descriptors(r.dir.string(), "") == kRxRingUnknown);
    INV(read_rx_ring_descriptors((r.dir / "absent").string(), "dev0") == kRxRingUnknown);
    // A directory where the attribute should be is unreadable, not zero.
    fs::remove(r.dir / "dev0" / kRxRingAttribute);
    fs::create_directories(r.dir / "dev0" / kRxRingAttribute);
    INV(read_rx_ring_descriptors(r.dir.string(), "dev0") == kRxRingUnknown);
}

void test_states_are_distinct()
{
    INV(kRxRingNotApplicable != kRxRingUnknown);
    INV(!rx_ring_is_number(kRxRingNotApplicable) && !rx_ring_is_number(kRxRingUnknown) && rx_ring_is_number(0) && rx_ring_is_number(160));
    INV(QueuePairCaps().rx_ring_descriptors == kRxRingNotApplicable); // the default (mock, Apple provider) is never checked
}

// The same values as tests/verbs/ring_contract.txt, which tools/check_ring_contract.py compares with the header and with the driver.
void test_contract_constants()
{
    INV(kRxRingReserveFrames == 31 && kRxRingFrameBytes == 4096);
    INV(sizeof kRxRingValidatedSizes / sizeof kRxRingValidatedSizes[0] == 2 && kRxRingValidatedSizes[0] == 32 && kRxRingValidatedSizes[1] == 160);
    INV(std::string(kRxRingAttribute) == "rx_ring_descriptors" && std::string(kInfinibandSysfsRoot) == "/sys/class/infiniband");
    // The 16 KiB geometry is exactly the larger validated size, and nothing but the larger size admits it.
    INV(rx_ring_required(16384, kW) == kRxRingValidatedSizes[1]);
    std::ifstream in(std::string(BOLTCCL_RING_CONTRACT_FILE));
    INV(static_cast<bool>(in));
    std::string line, sizes, reserve, attr, root, req;
    while (std::getline(in, line))
    {
        const auto eq = line.find('=');
        if (line.empty() || line[0] == '#' || eq == std::string::npos) continue;
        const std::string k = line.substr(0, eq), v = line.substr(eq + 1);
        if (k == "validated_sizes") sizes = v;
        if (k == "reserve_frames") reserve = v;
        if (k == "attribute") attr = v;
        if (k == "sysfs_root") root = v;
        if (k == "required_16k_w32") req = v;
    }
    INV(sizes == "32,160" && reserve == "31" && attr == kRxRingAttribute && root == kInfinibandSysfsRoot && req == "160");
}

} // namespace

int main(int argc, char **argv)
{
    const Test tests[] = {
        {"refusal_matrix", test_refusal_matrix},
        {"window_variants", test_window_variants},
        {"reason_text", test_reason_text},
        {"sysfs_reader", test_sysfs_reader},
        {"states_are_distinct", test_states_are_distinct},
        {"contract_constants", test_contract_constants},
    };
    return run_tests(tests, sizeof tests / sizeof tests[0], argc, argv);
}
