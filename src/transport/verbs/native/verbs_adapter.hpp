#pragma once

// The libibverbs / macOS RDMA adapter behind NativeFactory. Every Verbs call goes through this table, so object lifetime and partial
// initialisation failures can be tested without a device. Only built with BOLTCCL_ENABLE_NATIVE_VERBS.

#include "native_verbs.hpp"

#include <infiniband/verbs.h>

namespace boltccl::detail::verbs
{

struct VerbsCalls
{
    ibv_device **(*get_device_list)(int *count);
    void (*free_device_list)(ibv_device **list);
    const char *(*get_device_name)(ibv_device *device);
    ibv_context *(*open_device)(ibv_device *device);
    int (*close_device)(ibv_context *context);
    int (*query_port)(ibv_context *context, std::uint8_t port, ibv_port_attr *attr);
    int (*query_gid)(ibv_context *context, std::uint8_t port, int index, ibv_gid *gid);
    ibv_pd *(*alloc_pd)(ibv_context *context);
    int (*dealloc_pd)(ibv_pd *pd);
    ibv_mr *(*reg_mr_local_write)(ibv_pd *pd, void *base, std::size_t bytes);
    int (*dereg_mr)(ibv_mr *mr);
    ibv_cq *(*create_cq)(ibv_context *context, int entries);
    int (*destroy_cq)(ibv_cq *cq);
    ibv_qp *(*create_qp)(ibv_pd *pd, ibv_qp_init_attr *attr);
    int (*destroy_qp)(ibv_qp *qp);
    int (*modify_qp)(ibv_qp *qp, ibv_qp_attr *attr, int mask);
    int (*post_send)(ibv_qp *qp, ibv_send_wr *wr, ibv_send_wr **bad);
    int (*post_recv)(ibv_qp *qp, ibv_recv_wr *wr, ibv_recv_wr **bad);
    int (*poll_cq)(ibv_cq *cq, int count, ibv_wc *wc);
    // BCCL-6D, completion events (the idle policy Events). Left null by a table that has none: an endpoint opened with events then refuses.
    ibv_comp_channel *(*create_comp_channel)(ibv_context *context);
    int (*destroy_comp_channel)(ibv_comp_channel *channel);
    ibv_cq *(*create_cq_channel)(ibv_context *context, int entries, ibv_comp_channel *channel);
    int (*req_notify_cq)(ibv_cq *cq, int solicited_only);
    int (*get_cq_event)(ibv_comp_channel *channel, ibv_cq **cq, void **cq_context);
    void (*ack_cq_events)(ibv_cq *cq, unsigned int count);
    // BCCL-7I: where the Linux driver publishes the armed receive ring (<root>/<device>/rx_ring_descriptors). Null: /sys/class/infiniband. A test hook for the fake call
    // table; not read at all on macOS, where the ring is not applicable.
    const char *infiniband_sysfs_root = nullptr;
    // Queue depth accounting: 1 = the depth of a send or receive queue counts 4 KiB frames (the platform default on macOS, where TN3205 gives the depth in frames), 0 = it counts messages
    // (Linux provider), -1 = the platform default. A test hook for the fake call table.
    int frame_based_queue_depth = -1;
};

const VerbsCalls &system_verbs_calls();

std::shared_ptr<NativeFactory> make_verbs_factory(const VerbsCalls &calls);

} // namespace boltccl::detail::verbs
