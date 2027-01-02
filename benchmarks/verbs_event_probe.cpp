// BCCL-6E: the completion-event calls of the local Verbs provider, one at a time (see verbs_event_probe_core.hpp). No peer, no traffic.
//   verbs_event_probe --variant ctrl|chan|arm [--device NAME] [--stage-seconds N]
// One JSON line per event on stdout. Exit status: 0 every stage ran, 2 no device or no context, 3 a creation stage failed, 40 a stage did not return in time, 64 usage.
#include "verbs_event_probe_core.hpp"

#include <cstdlib>

namespace
{
using namespace boltccl::probe;

const ProbeCalls kReal = {
    [](int *n) { return ibv_get_device_list(n); },
    [](ibv_device **l) { ibv_free_device_list(l); },
    [](ibv_device *d) { return ibv_get_device_name(d); },
    [](ibv_device *d) { return ibv_open_device(d); },
    [](ibv_context *c) { return ibv_close_device(c); },
    [](ibv_context *c, std::uint8_t port, ibv_port_attr *a) { return ibv_query_port(c, port, a); },
    [](ibv_context *c) { return ibv_alloc_pd(c); },
    [](ibv_pd *p) { return ibv_dealloc_pd(p); },
    [](ibv_context *c) { return ibv_create_comp_channel(c); },
    [](ibv_comp_channel *ch) { return ibv_destroy_comp_channel(ch); },
    [](ibv_context *c, int entries, ibv_comp_channel *ch) { return ibv_create_cq(c, entries, nullptr, ch, 0); },
    [](ibv_cq *cq) { return ibv_destroy_cq(cq); },
    [](ibv_pd *p, ibv_qp_init_attr *a) { return ibv_create_qp(p, a); },
    [](ibv_qp *qp) { return ibv_destroy_qp(qp); },
    [](ibv_qp *qp, ibv_qp_attr *a, int mask) { return ibv_modify_qp(qp, a, mask); },
    [](ibv_cq *cq, int solicited_only) { return ibv_req_notify_cq(cq, solicited_only); },
    [](ibv_comp_channel *ch, ibv_cq **cq, void **ctx) { return ibv_get_cq_event(ch, cq, ctx); },
    [](ibv_cq *cq, unsigned n) { ibv_ack_cq_events(cq, n); },
};
} // namespace

int main(int argc, char **argv)
{
    ProbeConfig cfg;
    bool have_variant = false, bad = false;
    for (int i = 1; i < argc && !bad; ++i)
    {
        const std::string a = argv[i];
        if (a == "--variant" && i + 1 < argc)
        {
            const std::string v = argv[++i];
            have_variant = true;
            if (v == "ctrl") cfg.variant = Variant::Control;
            else if (v == "chan") cfg.variant = Variant::Channel;
            else if (v == "arm") cfg.variant = Variant::Arm;
            else bad = true;
        }
        else if (a == "--device" && i + 1 < argc) cfg.device = argv[++i];
        else if (a == "--stage-seconds" && i + 1 < argc) cfg.stage_seconds = static_cast<unsigned>(std::atoi(argv[++i]));
        else bad = true;
    }
    if (bad || !have_variant || cfg.stage_seconds < 1 || cfg.stage_seconds > 600)
    {
        std::fprintf(stderr, "usage: verbs_event_probe --variant ctrl|chan|arm [--device NAME] [--stage-seconds 1..600]\n");
        return 64;
    }
    return run_variant(kReal, cfg);
}
