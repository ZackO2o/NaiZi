#define _GNU_SOURCE
#include "naizi_ibv_bridge.h"

#include <infiniband/verbs.h>
#include <liburing.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <time.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/mman.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#ifndef IORING_ASYNC_CANCEL_ALL
#define IORING_ASYNC_CANCEL_ALL (1U << 0)
#endif
#ifndef IORING_ASYNC_CANCEL_ANY
#define IORING_ASYNC_CANCEL_ANY (1U << 2)
#endif
_Static_assert(IORING_ASYNC_CANCEL_ALL == (1U << 0), "IORING_ASYNC_CANCEL_ALL uapi bit mismatch");
_Static_assert(IORING_ASYNC_CANCEL_ANY == (1U << 2), "IORING_ASYNC_CANCEL_ANY uapi bit mismatch");

#define NAIZI_RDMA_TIMEOUT_NS (15ULL * 1000000000ULL) // 15s watchdog timeout (checked every 4096 polls -> 0ns hot overhead)
#define NAIZI_URING_TIMEOUT_SEC 15

static void naizi_log_wc_fault(
    const char* fn, int dir, int rail_id,
    struct ibv_qp* qp, const struct ibv_wc* wc, int poll_rc
) {
    int qp_state = -1;
    if (qp) {
        struct ibv_qp_attr attr;
        struct ibv_qp_init_attr iattr;
        memset(&attr, 0, sizeof(attr));
        memset(&iattr, 0, sizeof(iattr));
        if (ibv_query_qp(qp, &attr, IBV_QP_STATE, &iattr) == 0) {
            qp_state = (int)attr.qp_state;
        }
    }
    if (wc && poll_rc > 0) {
        fprintf(stderr,
                "[NaiZi RDMA] FAULT %s dir=%d rail=%d status=%d(%s) opcode=%u vendor_err=0x%x wr_id=0x%llx bytes=%u qp_state=%d errno=%d\n",
                fn, dir, rail_id, wc->status, ibv_wc_status_str(wc->status),
                (unsigned)wc->opcode, (unsigned)wc->vendor_err,
                (unsigned long long)wc->wr_id, (unsigned)wc->byte_len, qp_state, errno);
    } else {
        fprintf(stderr,
                "[NaiZi RDMA] FAULT %s dir=%d rail=%d poll_rc=%d qp_state=%d errno=%d(%s)\n",
                fn, dir, rail_id, poll_rc, qp_state, errno, strerror(errno));
    }
}

static inline uint64_t naizi_monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

#define NAIZI_RX_RING_DEPTH 128
#define NAIZI_RX_REPLENISH  32
#define NAIZI_CQ_DEPTH      256
#define NAIZI_MAX_INLINE    512

typedef struct {
    struct ibv_context* ctx;
    struct ibv_pd*      pd;
    struct ibv_td*      td;
    struct ibv_pd*      parent_pd;
    struct ibv_mr*      mr;
    struct ibv_cq*      cq_tx;
    struct ibv_cq*      cq_rx;
    struct ibv_qp*      qp;
    struct ibv_qp_ex*   qpx;
    int                 gid_index;
    enum ibv_mtu        active_mtu;
    uint32_t            max_inline;
    uint32_t            remote_rkey;
    uint64_t            remote_rx_addr[2];
    uint32_t            tx_unsignaled;
    uint32_t            tx_signaled_inflight;
    uint32_t            rx_consumed;
    uint64_t            rx_wr_ids[NAIZI_RX_REPLENISH];
} naizi_rail_t;

struct naizi_rdma_ctx {
    int        num_rails;
    uint32_t   dual_min_bytes;
    void*      uma_base;
    size_t     uma_bytes;
    naizi_rail_t rails[NAIZI_MAX_RAILS];
};

static int post_one_recv(naizi_rail_t* r, uint64_t wr_id) {
    struct ibv_recv_wr wr;
    struct ibv_recv_wr* bad_wr = NULL;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = wr_id;
    wr.num_sge = 0; //RDMA_WRITE_WITH_IMM consumes a 0-SGE recv WR!
    return ibv_post_recv(r->qp, &wr, &bad_wr);
}

static int flush_recv_replenish(naizi_rail_t* r) {
    uint32_t cnt = r->rx_consumed;
    if (cnt == 0) return 0;
    struct ibv_recv_wr wrs[NAIZI_RX_REPLENISH];
    struct ibv_recv_wr* bad_wr = NULL;
    for (uint32_t i = 0; i < cnt; ++i) {
        memset(&wrs[i], 0, sizeof(wrs[i]));
        wrs[i].wr_id = r->rx_wr_ids[i];
        wrs[i].num_sge = 0;
        wrs[i].next = (i + 1 < cnt) ? &wrs[i + 1] : NULL;
    }
    r->rx_consumed = 0;
    return ibv_post_recv(r->qp, &wrs[0], &bad_wr);
}

static int drain_tx_cq_one(naizi_rail_t* rail, int rail_id) {
    struct ibv_wc wc;
    uint32_t polls = 0;
    uint64_t t0 = 0;
    for (;;) {
        int n = ibv_poll_cq(rail->cq_tx, 1, &wc);
        if (n > 0) {
            if (wc.status != IBV_WC_SUCCESS) {
                naizi_log_wc_fault("drain_tx_cq_one", 0, rail_id, rail->qp, &wc, n);
                return -4;
            }
            if (rail->tx_signaled_inflight > 0) rail->tx_signaled_inflight--;
            return 0;
        } else if (n < 0) {
            naizi_log_wc_fault("drain_tx_cq_one", 0, rail_id, rail->qp, NULL, n);
            return -5;
        }
        if ((++polls & 4095u) == 0u) {
            uint64_t now = naizi_monotonic_ns();
            if (t0 == 0) t0 = now;
            else if (now - t0 > NAIZI_RDMA_TIMEOUT_NS) {
                fprintf(stderr, "[NaiZi RDMA] TX CQ timeout (>15s) on rail %d\n", rail_id);
                return -7;
            }
        }
    }
}

static int find_rocev2_ipv4_gid(struct ibv_context* ctx, int port_num, int preferred_idx) {
    if (preferred_idx >= 0) return preferred_idx;
    //Auto-detect RoCEv2 IPv4-mapped GID (::ffff:a.b.c.d) by checking sysfs type
    const char* dev_name = ibv_get_device_name(ctx->device);
    for (int i = 0; i < 16; ++i) {
        char path[256];
        char type_buf[64] = {0};
        snprintf(path, sizeof(path), "/sys/class/infiniband/%s/ports/%d/gid_attrs/types/%d", dev_name, port_num, i);
        FILE* f = fopen(path, "r");
        if (!f) continue;
        if (fgets(type_buf, sizeof(type_buf), f)) {
            fclose(f);
            if (strstr(type_buf, "RoCE v2") != NULL) {
                union ibv_gid g;
                if (ibv_query_gid(ctx, port_num, i, &g) == 0) {
                    //Check IPv4-mapped prefix 0000:0000:0000:0000:0000:ffff:xxxx:xxxx
                    if (g.raw[10] == 0xff && g.raw[11] == 0xff &&
                        (g.raw[12] | g.raw[13] | g.raw[14] | g.raw[15]) != 0) {
                        return i;
                    }
                }
            }
        } else {
            fclose(f);
        }
    }
    return 3; //Safe fallback on Ubuntu 24.04 Mellanox ConnectX-7
}

naizi_rdma_ctx_t* naizi_rdma_open(
    int num_rails,
    const char** dev_names,
    const int* gid_indices,
    void* uma_host_ptr,
    size_t uma_bytes,
    size_t rx0_offset,
    size_t rx1_offset,
    naizi_rail_endpoint_t* out_local_eps
) {
    if (num_rails < 1 || num_rails > NAIZI_MAX_RAILS) return NULL;
    int num_devs = 0;
    struct ibv_device** dev_list = ibv_get_device_list(&num_devs);
    if (!dev_list) {
        perror("ibv_get_device_list");
        return NULL;
    }

    naizi_rdma_ctx_t* out = (naizi_rdma_ctx_t*)calloc(1, sizeof(naizi_rdma_ctx_t));
    if (!out) {
        ibv_free_device_list(dev_list);
        return NULL;
    }
    out->num_rails = num_rails;
    out->dual_min_bytes = 16384; // Keep small AG (4-12 KiB) on 1 rail (~9 us); split >=16 KiB across dual rails!
    const char* dual_env = getenv("NAIZI_RDMA_DUAL_MIN_BYTES");
    if (dual_env && dual_env[0] != '\0') {
        long v = strtol(dual_env, NULL, 10);
        if (v >= 256 && v <= 1048576) out->dual_min_bytes = (uint32_t)v;
    }
    out->uma_base  = uma_host_ptr;
    out->uma_bytes = uma_bytes;

    for (int r = 0; r < num_rails; ++r) {
        struct ibv_device* found = NULL;
        for (int i = 0; i < num_devs; ++i) {
            if (strcmp(ibv_get_device_name(dev_list[i]), dev_names[r]) == 0) {
                found = dev_list[i];
                break;
            }
        }
        if (!found) {
            fprintf(stderr, "[NaiZi RDMA] Device not found: %s\n", dev_names[r]);
            ibv_free_device_list(dev_list);
            naizi_rdma_close(out);
            return NULL;
        }

        naizi_rail_t* rail = &out->rails[r];
        rail->ctx = ibv_open_device(found);
        if (!rail->ctx) { perror("ibv_open_device"); goto fail; }

        rail->pd = ibv_alloc_pd(rail->ctx);
        if (!rail->pd) { perror("ibv_alloc_pd"); goto fail; }

        //Lock-free Thread Domain (TD) + Parent Domain removes mlx5 spinlock on hot post_send/recv!
        struct ibv_pd* qp_pd = rail->pd;
        struct ibv_td_init_attr td_attr;
        memset(&td_attr, 0, sizeof(td_attr));
        rail->td = ibv_alloc_td(rail->ctx, &td_attr);
        if (rail->td) {
            struct ibv_parent_domain_init_attr p_attr;
            memset(&p_attr, 0, sizeof(p_attr));
            p_attr.pd = rail->pd;
            p_attr.td = rail->td;
            rail->parent_pd = ibv_alloc_parent_domain(rail->ctx, &p_attr);
            if (rail->parent_pd) {
                qp_pd = rail->parent_pd;
            }
        }

        int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        rail->mr = ibv_reg_mr(rail->pd, uma_host_ptr, uma_bytes, access);
#ifdef __linux__
        if (!rail->mr && errno == ENOMEM) {
            // Fallback for GB10 kernel 7.0.0-1019-nvidia ibv_reg_mr_iova2 ENOMEM on MADV_HUGEPAGE slabs.
            (void)madvise(uma_host_ptr, uma_bytes, MADV_NOHUGEPAGE);
            rail->mr = ibv_reg_mr(rail->pd, uma_host_ptr, uma_bytes, access);
        }
#endif
        if (!rail->mr) {
            int saved = errno;
            fprintf(stderr,
                "[NaiZi RDMA] ibv_reg_mr failed on %s (%zu MiB, errno=%d: %s). "
                "On DGX Spark kernel 7.0.0-1019-nvidia, verify LimitMEMLOCK=infinity or reduce NAIZI_KV_L2_REMOTE_MIB.\n",
                dev_names[r], uma_bytes / (1024 * 1024), saved, strerror(saved));
            goto fail;
        }

        rail->cq_tx = ibv_create_cq(rail->ctx, NAIZI_CQ_DEPTH, NULL, NULL, 0);
        rail->cq_rx = ibv_create_cq(rail->ctx, NAIZI_CQ_DEPTH, NULL, NULL, 0);
        if (!rail->cq_tx || !rail->cq_rx) { perror("ibv_create_cq"); goto fail; }

        //Extended QP (ibv_create_qp_ex + ibv_wr_*) for zero-lock direct BlueFlame WQE building!
        uint32_t try_inline[3] = { 924, NAIZI_MAX_INLINE, 256 };
        rail->qp = NULL;
        rail->qpx = NULL;
        rail->max_inline = 256;
        for (int ti = 0; ti < 3 && !rail->qp; ++ti) {
            struct ibv_qp_init_attr_ex qpx_attr;
            memset(&qpx_attr, 0, sizeof(qpx_attr));
            qpx_attr.send_cq = rail->cq_tx;
            qpx_attr.recv_cq = rail->cq_rx;
            qpx_attr.qp_type = IBV_QPT_RC;
            qpx_attr.cap.max_send_wr  = NAIZI_CQ_DEPTH;
            qpx_attr.cap.max_recv_wr  = NAIZI_RX_RING_DEPTH;
            qpx_attr.cap.max_send_sge = 1;
            qpx_attr.cap.max_recv_sge = 1;
            qpx_attr.cap.max_inline_data = try_inline[ti];
            qpx_attr.pd = qp_pd;
            qpx_attr.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
            qpx_attr.send_ops_flags = IBV_QP_EX_WITH_RDMA_WRITE
                                    | IBV_QP_EX_WITH_RDMA_WRITE_WITH_IMM
                                    | IBV_QP_EX_WITH_RDMA_READ;
            rail->qp = ibv_create_qp_ex(rail->ctx, &qpx_attr);
            if (rail->qp) {
                rail->qpx = ibv_qp_to_qp_ex(rail->qp);
                rail->max_inline = qpx_attr.cap.max_inline_data;
            }
        }
        if (!rail->qp) {
            //Safe fallback to legacy ibv_create_qp
            struct ibv_qp_init_attr qp_attr;
            memset(&qp_attr, 0, sizeof(qp_attr));
            qp_attr.send_cq = rail->cq_tx;
            qp_attr.recv_cq = rail->cq_rx;
            qp_attr.qp_type = IBV_QPT_RC;
            qp_attr.cap.max_send_wr  = NAIZI_CQ_DEPTH;
            qp_attr.cap.max_recv_wr  = NAIZI_RX_RING_DEPTH;
            qp_attr.cap.max_send_sge = 1;
            qp_attr.cap.max_recv_sge = 1;
            qp_attr.cap.max_inline_data = 256;
            rail->qp = ibv_create_qp(qp_pd, &qp_attr);
            if (!rail->qp) { perror("ibv_create_qp"); goto fail; }
            rail->max_inline = qp_attr.cap.max_inline_data;
        }

        struct ibv_qp_attr init_attr;
        memset(&init_attr, 0, sizeof(init_attr));
        init_attr.qp_state        = IBV_QPS_INIT;
        init_attr.pkey_index      = 0;
        init_attr.port_num        = 1;
        init_attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        if (ibv_modify_qp(rail->qp, &init_attr,
                          IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
            perror("ibv_modify_qp(INIT)");
            goto fail;
        }

        struct ibv_port_attr port_attr;
        if (ibv_query_port(rail->ctx, 1, &port_attr) != 0) { perror("ibv_query_port"); goto fail; }
        rail->active_mtu = port_attr.active_mtu ? port_attr.active_mtu : IBV_MTU_4096;

        rail->gid_index = find_rocev2_ipv4_gid(rail->ctx, 1, gid_indices ? gid_indices[r] : -1);
        union ibv_gid local_gid;
        if (ibv_query_gid(rail->ctx, 1, rail->gid_index, &local_gid) != 0) {
            perror("ibv_query_gid");
            goto fail;
        }

        fprintf(stderr, "[NaiZi RDMA] Rail %d (%s): QPN=%u GID_idx=%d MTU=%d TD=%s WR_EX=%s inline=%u dual>=%uB\n",
                r, dev_names[r], rail->qp->qp_num, rail->gid_index, port_attr.active_mtu,
                rail->parent_pd ? "lockfree" : "legacy",
                rail->qpx ? "yes" : "no",
                rail->max_inline, out->dual_min_bytes);

        naizi_rail_endpoint_t* ep = &out_local_eps[r];
        memset(ep, 0, sizeof(*ep));
        ep->qpn      = rail->qp->qp_num;
        ep->psn      = 0x12340 + (uint32_t)r;
        ep->rkey     = rail->mr->rkey;
        ep->lid      = port_attr.lid;
        ep->rx0_addr = (uint64_t)((uintptr_t)uma_host_ptr + rx0_offset);
        ep->rx1_addr = (uint64_t)((uintptr_t)uma_host_ptr + rx1_offset);
        memcpy(ep->gid, local_gid.raw, 16);
    }

    ibv_free_device_list(dev_list);
    return out;

fail:
    ibv_free_device_list(dev_list);
    naizi_rdma_close(out);
    return NULL;
}

int naizi_rdma_connect(
    naizi_rdma_ctx_t* ctx,
    const naizi_rail_endpoint_t* remote_eps
) {
    for (int r = 0; r < ctx->num_rails; ++r) {
        naizi_rail_t* rail = &ctx->rails[r];
        const naizi_rail_endpoint_t* rem = &remote_eps[r];
        rail->remote_rkey       = rem->rkey;
        rail->remote_rx_addr[0] = rem->rx0_addr;
        rail->remote_rx_addr[1] = rem->rx1_addr;

        //Pre-post recv ring BEFORE RTR
        for (int i = 0; i < NAIZI_RX_RING_DEPTH; ++i) {
            if (post_one_recv(rail, (uint64_t)i) != 0) {
                perror("ibv_post_recv(init)");
                return -1;
            }
        }

        // Support switched & routed RoCEv2 fabrics: query active port MTU (optional NAIZI_ROCE_MTU clamp)
        // and configurable TC/SL/hop_limit/timeout/retry_cnt (default hop_limit=64 works on L2 switchless & L3 routed).
        enum ibv_mtu eff_mtu = rail->active_mtu ? rail->active_mtu : IBV_MTU_4096;
        const char* env_mtu = getenv("NAIZI_ROCE_MTU");
        if (env_mtu && env_mtu[0]) {
            int m = atoi(env_mtu);
            enum ibv_mtu req_mtu = (m <= 256) ? IBV_MTU_256 : (m <= 512) ? IBV_MTU_512
                                 : (m <= 1024) ? IBV_MTU_1024 : (m <= 2048) ? IBV_MTU_2048 : IBV_MTU_4096;
            if (req_mtu < eff_mtu) eff_mtu = req_mtu;
        }
        const char* env_tc = getenv("NAIZI_ROCE_TC");
        uint8_t eff_tc = (env_tc && env_tc[0]) ? (uint8_t)(atoi(env_tc) & 0xFF) : 0;
        const char* env_sl = getenv("NAIZI_ROCE_SL");
        uint8_t eff_sl = (env_sl && env_sl[0]) ? (uint8_t)(atoi(env_sl) & 0x7) : 0;
        const char* env_hop = getenv("NAIZI_ROCE_HOP_LIMIT");
        int hop_v = (env_hop && env_hop[0]) ? atoi(env_hop) : 64;
        if (hop_v < 1) hop_v = 1;
        if (hop_v > 255) hop_v = 255;
        const char* env_to = getenv("NAIZI_ROCE_TIMEOUT");
        int to_v = (env_to && env_to[0]) ? atoi(env_to) : 16;
        if (to_v < 1) to_v = 1;
        if (to_v > 31) to_v = 31;
        const char* env_rc = getenv("NAIZI_ROCE_RETRY_CNT");
        int rc_v = (env_rc && env_rc[0]) ? atoi(env_rc) : 7;
        if (rc_v < 0) rc_v = 0;
        if (rc_v > 7) rc_v = 7;

        struct ibv_qp_attr rtr;
        memset(&rtr, 0, sizeof(rtr));
        rtr.qp_state              = IBV_QPS_RTR;
        rtr.path_mtu              = eff_mtu;
        rtr.dest_qp_num           = rem->qpn;
        rtr.rq_psn                = rem->psn;
        rtr.max_dest_rd_atomic    = 16;
        rtr.min_rnr_timer         = 12;
        rtr.ah_attr.is_global     = 1;
        rtr.ah_attr.dlid          = rem->lid;
        rtr.ah_attr.sl            = eff_sl;
        rtr.ah_attr.src_path_bits = 0;
        rtr.ah_attr.port_num      = 1;
        rtr.ah_attr.grh.sgid_index = (uint8_t)rail->gid_index;
        rtr.ah_attr.grh.hop_limit  = (uint8_t)hop_v;
        rtr.ah_attr.grh.traffic_class = eff_tc;
        memcpy(rtr.ah_attr.grh.dgid.raw, rem->gid, 16);

        if (ibv_modify_qp(rail->qp, &rtr,
                          IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                          IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                          IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
            perror("ibv_modify_qp(RTR)");
            return -2;
        }

        struct ibv_qp_attr rts;
        memset(&rts, 0, sizeof(rts));
        rts.qp_state      = IBV_QPS_RTS;
        rts.timeout       = (uint8_t)to_v;
        rts.retry_cnt     = (uint8_t)rc_v;
        rts.rnr_retry     = 7;
        rts.sq_psn        = 0x12340 + (uint32_t)r;
        rts.max_rd_atomic = 16;

        if (ibv_modify_qp(rail->qp, &rts,
                          IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                          IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
            perror("ibv_modify_qp(RTS)");
            return -3;
        }
    }
    return 0;
}

int naizi_rdma_exchange(
    naizi_rdma_ctx_t* ctx,
    size_t local_tx_offset,
    uint32_t slot,
    uint32_t bytes,
    uint32_t seq
) {
    const int nr = ctx->num_rails;
    const uintptr_t local_base = (uintptr_t)ctx->uma_base + local_tx_offset;

    //Single-rail for <= dual_min_bytes (16KB default -> M=1 10KB!) halves WQE/CQ overhead;
    //Dual-rail 50/50 split above 16KB saturates both PCIe Gen5 x4 ConnectX-7 links in parallel!
    int active_rails = (nr == 2 && bytes > ctx->dual_min_bytes) ? 2 : 1;
    uint32_t off0 = 0;
    uint32_t len0 = (active_rails == 2) ? ((bytes / 2u) & ~63u) : bytes;
    if (len0 == 0) len0 = bytes;
    uint32_t off1 = len0;
    uint32_t len1 = bytes - len0;
    if (active_rails == 2 && len1 == 0) active_rails = 1;

    uint32_t rail_off[2] = { off0, off1 };
    uint32_t rail_len[2] = { len0, len1 };
    int rail_idx[2] = { (active_rails == 1) ? (int)(seq % (uint32_t)nr) : 0, 1 };

    //1. Fire RDMA_WRITE_WITH_IMM on active rails (lock-free ibv_wr_* + unsignaled 31/32 WRs!)
    for (int k = 0; k < active_rails; ++k) {
        const int rid = rail_idx[k];
        naizi_rail_t* rail = &ctx->rails[rid];
        while (rail->tx_signaled_inflight >= 2) {
            int rc = drain_tx_cq_one(rail, rid);
            if (rc != 0) return rc;
        }
        const int do_sig = (rail->tx_unsignaled >= 31);
        if (do_sig) {
            rail->tx_unsignaled = 0;
            rail->tx_signaled_inflight++;
        } else {
            rail->tx_unsignaled++;
        }
        const uint32_t flags = (do_sig ? IBV_SEND_SIGNALED : 0u)
                             | ((rail_len[k] <= rail->max_inline) ? IBV_SEND_INLINE : 0u);
        const uint64_t laddr = (uint64_t)(local_base + rail_off[k]);
        const uint64_t raddr = rail->remote_rx_addr[slot & 1u] + rail_off[k];
        const uint64_t wid   = ((uint64_t)seq << 2) | (uint64_t)k;

        if (rail->qpx) {
            ibv_wr_start(rail->qpx);
            rail->qpx->wr_id = wid;
            rail->qpx->wr_flags = flags;
            ibv_wr_rdma_write_imm(rail->qpx, rail->remote_rkey, raddr, seq);
            ibv_wr_set_sge(rail->qpx, rail->mr->lkey, laddr, rail_len[k]);
            if (ibv_wr_complete(rail->qpx) != 0) {
                perror("ibv_wr_complete(exchange)");
                return -1;
            }
        } else {
            struct ibv_sge sge;
            sge.addr   = laddr;
            sge.length = rail_len[k];
            sge.lkey   = rail->mr->lkey;

            struct ibv_send_wr wr;
            struct ibv_send_wr* bad_wr = NULL;
            memset(&wr, 0, sizeof(wr));
            wr.wr_id      = wid;
            wr.sg_list    = &sge;
            wr.num_sge    = 1;
            wr.opcode     = IBV_WR_RDMA_WRITE_WITH_IMM;
            wr.imm_data   = seq;
            wr.send_flags = flags;
            wr.wr.rdma.remote_addr = raddr;
            wr.wr.rdma.rkey        = rail->remote_rkey;

            if (ibv_post_send(rail->qp, &wr, &bad_wr) != 0) {
                perror("ibv_post_send");
                return -1;
            }
        }
    }

    //2. Poll RX completions ONLY (guarantees peer's RDMA write is globally visible in our UMA!
    //   Double-buffered tx[seq&1] is proven idle by seq+2 since peer cannot start seq+1 before receiving our seq!)
    int rx_done[2] = {0, 0};
    int total_rx = 0;
    struct ibv_wc wc;
    uint32_t polls = 0;
    uint64_t t0 = 0;

    while (total_rx < active_rails) {
        for (int k = 0; k < active_rails; ++k) {
            if (rx_done[k]) continue;
            const int rid = rail_idx[k];
            naizi_rail_t* rail = &ctx->rails[rid];
            int n = ibv_poll_cq(rail->cq_rx, 1, &wc);
            if (n > 0) {
                if (wc.status != IBV_WC_SUCCESS) {
                    fprintf(stderr, "[NaiZi RDMA] RX WC error status=%d (%s) on rail %d\n",
                            wc.status, ibv_wc_status_str(wc.status), rid);
                    return -2;
                }
                //Batch-replenish 32 recv WRs at once (-97% RQ doorbell MMIO!)
                rail->rx_wr_ids[rail->rx_consumed++] = wc.wr_id;
                if (rail->rx_consumed >= NAIZI_RX_REPLENISH) {
                    if (flush_recv_replenish(rail) != 0) {
                        perror("ibv_post_recv(batch)");
                        return -6;
                    }
                }
                rx_done[k] = 1;
                total_rx++;
            } else if (n < 0) {
                return -3;
            }
        }
        if (total_rx < active_rails && ((++polls & 4095u) == 0u)) {
            uint64_t now = naizi_monotonic_ns();
            if (t0 == 0) t0 = now;
            else if (now - t0 > NAIZI_RDMA_TIMEOUT_NS) {
                fprintf(stderr, "[NaiZi RDMA] RX exchange timeout (>15s) seq=%u bytes=%u\n", seq, bytes);
                return -7;
            }
        }
    }
    return 0;
}

static int naizi_rdma_onesided_op(
    naizi_rdma_ctx_t* ctx,
    enum ibv_wr_opcode opcode,
    size_t local_offset,
    size_t remote_offset,
    size_t bytes
) {
    if (!ctx || bytes == 0) return 0;
    const int nr = ctx->num_rails;
    const size_t max_chunk = 16ULL * 1024ULL * 1024ULL; //16 MiB per WR per rail (32 MiB/round dual-rail)
    size_t done = 0;

    while (done < bytes) {
        size_t rem = bytes - done;
        int active = (nr == 2 && rem >= 8192) ? 2 : 1;
        size_t len0, len1;
        if (active == 2) {
            size_t round_bytes = (rem > max_chunk * 2) ? (max_chunk * 2) : rem;
            len0 = (round_bytes / 2) & ~63ULL;
            if (len0 == 0) len0 = round_bytes;
            len1 = round_bytes - len0;
            if (len1 == 0) active = 1;
        } else {
            len0 = (rem > max_chunk) ? max_chunk : rem;
            len1 = 0;
        }

        size_t r_off[2] = { done, done + len0 };
        size_t r_len[2] = { len0, len1 };
        int posted = 0;

        for (int k = 0; k < active; ++k) {
            naizi_rail_t* rail = &ctx->rails[k];
            while (rail->tx_signaled_inflight > 0) {
                int rc = drain_tx_cq_one(rail, k);
                if (rc != 0) return rc;
            }
            const uint64_t laddr = (uint64_t)((uintptr_t)ctx->uma_base + local_offset + r_off[k]);
            const uint64_t raddr = rail->remote_rx_addr[0] + remote_offset + r_off[k];
            const uint64_t wid   = 0x6b000000ULL | (uint64_t)k;
            if (rail->qpx) {
                ibv_wr_start(rail->qpx);
                rail->qpx->wr_id = wid;
                rail->qpx->wr_flags = IBV_SEND_SIGNALED;
                if (opcode == IBV_WR_RDMA_READ) {
                    ibv_wr_rdma_read(rail->qpx, rail->remote_rkey, raddr);
                } else {
                    ibv_wr_rdma_write(rail->qpx, rail->remote_rkey, raddr);
                }
                ibv_wr_set_sge(rail->qpx, rail->mr->lkey, laddr, (uint32_t)r_len[k]);
                if (ibv_wr_complete(rail->qpx) != 0) {
                    perror("ibv_wr_complete(onesided)");
                    return -1;
                }
            } else {
                struct ibv_sge sge;
                sge.addr   = laddr;
                sge.length = (uint32_t)r_len[k];
                sge.lkey   = rail->mr->lkey;

                struct ibv_send_wr wr;
                struct ibv_send_wr* bad_wr = NULL;
                memset(&wr, 0, sizeof(wr));
                wr.wr_id      = wid;
                wr.sg_list    = &sge;
                wr.num_sge    = 1;
                wr.opcode     = opcode;
                wr.send_flags = IBV_SEND_SIGNALED;
                wr.wr.rdma.remote_addr = raddr;
                wr.wr.rdma.rkey        = rail->remote_rkey;

                if (ibv_post_send(rail->qp, &wr, &bad_wr) != 0) {
                    perror("ibv_post_send(onesided)");
                    return -1;
                }
            }
            posted++;
        }

        int tx_done[2] = {0, 0};
        int total = 0;
        uint32_t polls = 0;
        uint64_t t0 = 0;
        struct ibv_wc wc;
        while (total < posted) {
            for (int k = 0; k < active; ++k) {
                if (tx_done[k]) continue;
                int n = ibv_poll_cq(ctx->rails[k].cq_tx, 1, &wc);
                if (n > 0) {
                    if (wc.status != IBV_WC_SUCCESS) {
                        fprintf(stderr, "[NaiZi KV-RDMA] onesided op=%d WC err=%d (%s) rail=%d\n",
                                (int)opcode, wc.status, ibv_wc_status_str(wc.status), k);
                        return -2;
                    }
                    tx_done[k] = 1;
                    total++;
                } else if (n < 0) {
                    return -3;
                }
            }
            if (total < posted && (++polls & 4095u) == 0u) {
                uint64_t now = naizi_monotonic_ns();
                if (t0 == 0) t0 = now;
                else if (now - t0 > NAIZI_RDMA_TIMEOUT_NS) {
                    fprintf(stderr, "[NaiZi KV-RDMA] onesided op=%d timeout (>15s)\n", (int)opcode);
                    return -7;
                }
            }
        }
        done += len0 + len1;
    }
    return 0;
}

int naizi_rdma_onesided_write(
    naizi_rdma_ctx_t* ctx,
    size_t local_offset,
    size_t remote_offset,
    size_t bytes
) {
    return naizi_rdma_onesided_op(ctx, IBV_WR_RDMA_WRITE, local_offset, remote_offset, bytes);
}

int naizi_rdma_onesided_read(
    naizi_rdma_ctx_t* ctx,
    size_t local_offset,
    size_t remote_offset,
    size_t bytes
) {
    return naizi_rdma_onesided_op(ctx, IBV_WR_RDMA_READ, local_offset, remote_offset, bytes);
}

void naizi_rdma_close(naizi_rdma_ctx_t* ctx) {
    if (!ctx) return;
    for (int r = 0; r < ctx->num_rails; ++r) {
        naizi_rail_t* rail = &ctx->rails[r];
        if (rail->qp)        ibv_destroy_qp(rail->qp);
        if (rail->cq_tx)     ibv_destroy_cq(rail->cq_tx);
        if (rail->cq_rx)     ibv_destroy_cq(rail->cq_rx);
        if (rail->mr)        ibv_dereg_mr(rail->mr);
        if (rail->parent_pd) ibv_dealloc_pd(rail->parent_pd);
        if (rail->td)        ibv_dealloc_td(rail->td);
        if (rail->pd)        ibv_dealloc_pd(rail->pd);
        if (rail->ctx)       ibv_close_device(rail->ctx);
    }
    free(ctx);
}

//============================================================================
//Generic Multi-Peer N-Rank Ring/Mesh Dual-Rail RoCEv2 Transport (TP=2/4/8)
//============================================================================
struct naizi_rdma_mesh_ctx {
    int rank;
    int world_size;
    int num_rails;
    int num_neighbors; // 1 for world_size==2 (P2P); 2 for world_size>=3 (next=0, prev=1)
    naizi_rdma_ctx_t* neighbors[2];
};

naizi_rdma_mesh_ctx_t* naizi_rdma_mesh_open(
    int rank,
    int world_size,
    int num_rails,
    const char** dev_names,
    const int* gid_indices,
    void* uma_host_ptr,
    size_t uma_bytes,
    size_t rx0_offset,
    size_t rx1_offset,
    naizi_rail_endpoint_t* out_neighbor_eps
) {
    if (world_size < 2 || world_size > NAIZI_MAX_PEERS || rank < 0 || rank >= world_size) {
        return NULL;
    }
    naizi_rdma_mesh_ctx_t* m = (naizi_rdma_mesh_ctx_t*)calloc(1, sizeof(naizi_rdma_mesh_ctx_t));
    if (!m) return NULL;
    m->rank = rank;
    m->world_size = world_size;
    m->num_rails = num_rails;
    m->num_neighbors = (world_size == 2) ? 1 : 2;
    for (int n = 0; n < m->num_neighbors; ++n) {
        m->neighbors[n] = naizi_rdma_open(
            num_rails, dev_names, gid_indices,
            uma_host_ptr, uma_bytes, rx0_offset, rx1_offset,
            out_neighbor_eps + (size_t)n * (size_t)num_rails
        );
        if (!m->neighbors[n]) {
            naizi_rdma_mesh_close(m);
            return NULL;
        }
    }
    return m;
}

int naizi_rdma_mesh_connect(
    naizi_rdma_mesh_ctx_t* mesh,
    const naizi_rail_endpoint_t* remote_neighbor_eps
) {
    if (!mesh) return -1;
    for (int n = 0; n < mesh->num_neighbors; ++n) {
        int rc = naizi_rdma_connect(
            mesh->neighbors[n],
            remote_neighbor_eps + (size_t)n * (size_t)mesh->num_rails
        );
        if (rc != 0) return rc;
    }
    return 0;
}

int naizi_rdma_mesh_ring_step(
    naizi_rdma_mesh_ctx_t* mesh,
    size_t local_tx_offset,
    uint32_t recv_slot,
    uint32_t bytes,
    uint32_t seq
) {
    if (!mesh) return -1;
    if (mesh->num_neighbors == 1) {
        //TP=2: direct 1-hop zero-copy fast path
        return naizi_rdma_exchange(mesh->neighbors[0], local_tx_offset, recv_slot, bytes, seq);
    }
    //TP=4/8 Ring step: post RDMA_WRITE_WITH_IMM to ring_next (neighbors[0]), poll RX from ring_prev (neighbors[1])
    naizi_rdma_ctx_t* tx_ctx = mesh->neighbors[0];
    naizi_rdma_ctx_t* rx_ctx = mesh->neighbors[1];
    const int nr = tx_ctx->num_rails;
    const uintptr_t local_base = (uintptr_t)tx_ctx->uma_base + local_tx_offset;
    int active_rails = (nr == 2 && bytes > tx_ctx->dual_min_bytes) ? 2 : 1;
    uint32_t len0 = (active_rails == 2) ? ((bytes / 2u) & ~63u) : bytes;
    if (len0 == 0) len0 = bytes;
    uint32_t len1 = bytes - len0;
    if (active_rails == 2 && len1 == 0) active_rails = 1;
    uint32_t rail_off[2] = { 0u, len0 };
    uint32_t rail_len[2] = { len0, len1 };
    int rail_idx[2] = { (active_rails == 1) ? (int)(seq % (uint32_t)nr) : 0, 1 };

    for (int k = 0; k < active_rails; ++k) {
        const int rid = rail_idx[k];
        naizi_rail_t* rail = &tx_ctx->rails[rid];
        while (rail->tx_signaled_inflight >= 2) {
            int rc = drain_tx_cq_one(rail, rid);
            if (rc != 0) return rc;
        }
        const int do_sig = (rail->tx_unsignaled >= 31);
        if (do_sig) { rail->tx_unsignaled = 0; rail->tx_signaled_inflight++; }
        else { rail->tx_unsignaled++; }
        const uint32_t flags = (do_sig ? IBV_SEND_SIGNALED : 0u)
                             | ((rail_len[k] <= rail->max_inline) ? IBV_SEND_INLINE : 0u);
        const uint64_t laddr = (uint64_t)(local_base + rail_off[k]);
        const uint64_t raddr = rail->remote_rx_addr[recv_slot & 1u] + rail_off[k];
        const uint64_t wid   = ((uint64_t)seq << 2) | (uint64_t)k;
        if (rail->qpx) {
            ibv_wr_start(rail->qpx);
            rail->qpx->wr_id = wid;
            rail->qpx->wr_flags = flags;
            ibv_wr_rdma_write_imm(rail->qpx, rail->remote_rkey, raddr, seq);
            ibv_wr_set_sge(rail->qpx, rail->mr->lkey, laddr, rail_len[k]);
            if (ibv_wr_complete(rail->qpx) != 0) return -1;
        } else {
            struct ibv_sge sge = { laddr, rail_len[k], rail->mr->lkey };
            struct ibv_send_wr wr;
            struct ibv_send_wr* bad_wr = NULL;
            memset(&wr, 0, sizeof(wr));
            wr.wr_id = wid; wr.sg_list = &sge; wr.num_sge = 1;
            wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM; wr.imm_data = seq; wr.send_flags = flags;
            wr.wr.rdma.remote_addr = raddr; wr.wr.rdma.rkey = rail->remote_rkey;
            if (ibv_post_send(rail->qp, &wr, &bad_wr) != 0) return -1;
        }
    }

    int rx_done[2] = {0, 0};
    int total_rx = 0;
    struct ibv_wc wc;
    uint32_t polls = 0;
    uint64_t t0 = 0;
    while (total_rx < active_rails) {
        for (int k = 0; k < active_rails; ++k) {
            if (rx_done[k]) continue;
            const int rid = rail_idx[k];
            naizi_rail_t* rail = &rx_ctx->rails[rid];
            int n = ibv_poll_cq(rail->cq_rx, 1, &wc);
            if (n > 0) {
                if (wc.status != IBV_WC_SUCCESS) return -2;
                rail->rx_wr_ids[rail->rx_consumed++] = wc.wr_id;
                if (rail->rx_consumed >= NAIZI_RX_REPLENISH && flush_recv_replenish(rail) != 0) return -6;
                rx_done[k] = 1;
                total_rx++;
            } else if (n < 0) {
                return -3;
            }
        }
        if (total_rx < active_rails && ((++polls & 4095u) == 0u)) {
            uint64_t now = naizi_monotonic_ns();
            if (t0 == 0) t0 = now;
            else if (now - t0 > NAIZI_RDMA_TIMEOUT_NS) return -7;
        }
    }
    return 0;
}

static inline float bf16_bits_to_f32_c(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t f32_to_bf16_bits_c(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

static void bf16_add_inplace_c(uint16_t* dst, const uint16_t* src, uint32_t n) {
    uint32_t i = 0;
#if defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        uint16x4_t a16 = vld1_u16(dst + i);
        uint16x4_t b16 = vld1_u16(src + i);
        uint32x4_t a32 = vshlq_n_u32(vmovl_u16(a16), 16);
        uint32x4_t b32 = vshlq_n_u32(vmovl_u16(b16), 16);
        float32x4_t sum = vaddq_f32(vreinterpretq_f32_u32(a32), vreinterpretq_f32_u32(b32));
        uint32x4_t su = vreinterpretq_u32_f32(sum);
        uint32x4_t lsb = vandq_u32(vshrq_n_u32(su, 16), vdupq_n_u32(1u));
        uint32x4_t rounded = vshrq_n_u32(vaddq_u32(su, vaddq_u32(vdupq_n_u32(0x7FFFu), lsb)), 16);
        vst1_u16(dst + i, vmovn_u32(rounded));
    }
#endif
    for (; i < n; ++i) {
        dst[i] = f32_to_bf16_bits_c(bf16_bits_to_f32_c(dst[i]) + bf16_bits_to_f32_c(src[i]));
    }
}

int naizi_rdma_mesh_allreduce_bf16(
    naizi_rdma_mesh_ctx_t* mesh,
    size_t data_offset,
    size_t rx0_offset,
    size_t rx1_offset,
    uint32_t num_elems,
    uint32_t base_seq
) {
    if (!mesh || mesh->world_size < 2 || num_elems == 0) return -1;
    const int ws = mesh->world_size;
    const int rank = mesh->rank;
    uint8_t* base = (uint8_t*)mesh->neighbors[0]->uma_base;
    const size_t rx_offs[2] = { rx0_offset, rx1_offset };

    // Fast path for TP2 (single direct exchange + NEON sum)
    if (ws == 2) {
        uint32_t bytes = num_elems * 2u;
        uint32_t slot = base_seq & 1u;
        int rc = naizi_rdma_mesh_ring_step(mesh, data_offset, slot, bytes, base_seq);
        if (rc != 0) return rc;
        bf16_add_inplace_c((uint16_t*)(base + data_offset), (const uint16_t*)(base + rx_offs[slot]), num_elems);
        return 0;
    }

    // Generic N-node Ring Reduce-Scatter (ws - 1 hops) + Ring AllGather (ws - 1 hops)
    uint32_t chunk_elems = (num_elems + (uint32_t)ws - 1u) / (uint32_t)ws;
    uint32_t seq = base_seq;
    for (int step = 0; step < ws - 1; ++step) {
        int send_chunk = (rank - step + ws) % ws;
        int recv_chunk = (rank - step - 1 + ws) % ws;
        uint32_t s_lo = (uint32_t)send_chunk * chunk_elems;
        uint32_t s_cnt = (s_lo < num_elems) ? ((num_elems - s_lo) < chunk_elems ? (num_elems - s_lo) : chunk_elems) : 0u;
        uint32_t r_lo = (uint32_t)recv_chunk * chunk_elems;
        uint32_t r_cnt = (r_lo < num_elems) ? ((num_elems - r_lo) < chunk_elems ? (num_elems - r_lo) : chunk_elems) : 0u;
        uint32_t xfer_bytes = (s_cnt > r_cnt ? s_cnt : r_cnt) * 2u;
        if (xfer_bytes == 0) xfer_bytes = 64u;
        uint32_t slot = seq & 1u;
        int rc = naizi_rdma_mesh_ring_step(mesh, data_offset + (size_t)s_lo * 2u, slot, xfer_bytes, seq);
        if (rc != 0) return rc;
        if (r_cnt > 0) {
            bf16_add_inplace_c(
                (uint16_t*)(base + data_offset + (size_t)r_lo * 2u),
                (const uint16_t*)(base + rx_offs[slot]),
                r_cnt
            );
        }
        seq++;
    }
    for (int step = 0; step < ws - 1; ++step) {
        int send_chunk = (rank + 1 - step + ws) % ws;
        int recv_chunk = (rank - step + ws) % ws;
        uint32_t s_lo = (uint32_t)send_chunk * chunk_elems;
        uint32_t s_cnt = (s_lo < num_elems) ? ((num_elems - s_lo) < chunk_elems ? (num_elems - s_lo) : chunk_elems) : 0u;
        uint32_t r_lo = (uint32_t)recv_chunk * chunk_elems;
        uint32_t r_cnt = (r_lo < num_elems) ? ((num_elems - r_lo) < chunk_elems ? (num_elems - r_lo) : chunk_elems) : 0u;
        uint32_t xfer_bytes = (s_cnt > r_cnt ? s_cnt : r_cnt) * 2u;
        if (xfer_bytes == 0) xfer_bytes = 64u;
        uint32_t slot = seq & 1u;
        int rc = naizi_rdma_mesh_ring_step(mesh, data_offset + (size_t)s_lo * 2u, slot, xfer_bytes, seq);
        if (rc != 0) return rc;
        if (r_cnt > 0) {
            memcpy(base + data_offset + (size_t)r_lo * 2u, base + rx_offs[slot], (size_t)r_cnt * 2u);
        }
        seq++;
    }
    return 0;
}

int naizi_rdma_mesh_allgather(
    naizi_rdma_mesh_ctx_t* mesh,
    size_t base_offset,
    size_t rx0_offset,
    size_t rx1_offset,
    uint32_t chunk_bytes,
    uint32_t base_seq
) {
    if (!mesh || mesh->world_size < 2 || chunk_bytes == 0) return -1;
    const int ws = mesh->world_size;
    const int rank = mesh->rank;
    uint8_t* base = (uint8_t*)mesh->neighbors[0]->uma_base;
    const size_t rx_offs[2] = { rx0_offset, rx1_offset };
    uint32_t seq = base_seq;
    for (int step = 0; step < ws - 1; ++step) {
        int send_chunk = (rank - step + ws) % ws;
        int recv_chunk = (rank - step - 1 + ws) % ws;
        uint32_t slot = seq & 1u;
        int rc = naizi_rdma_mesh_ring_step(
            mesh,
            base_offset + (size_t)send_chunk * chunk_bytes,
            slot,
            chunk_bytes,
            seq
        );
        if (rc != 0) return rc;
        memcpy(base + base_offset + (size_t)recv_chunk * chunk_bytes, base + rx_offs[slot], chunk_bytes);
        seq++;
    }
    return 0;
}

int naizi_rdma_probe_devices(void) {
    int num_devs = 0;
    struct ibv_device** dev_list = ibv_get_device_list(&num_devs);
    if (!dev_list || num_devs <= 0) {
        fprintf(stderr, "[NaiZi Probe] No InfiniBand/RoCEv2 HCAs found.\n");
        if (dev_list) ibv_free_device_list(dev_list);
        return 0;
    }
    printf("[NaiZi Probe] Found %d RDMA HCA(s):\n", num_devs);
    int active_count = 0;
    for (int i = 0; i < num_devs; ++i) {
        const char* name = ibv_get_device_name(dev_list[i]);
        struct ibv_context* ctx = ibv_open_device(dev_list[i]);
        if (!ctx) continue;
        struct ibv_port_attr pattr;
        if (ibv_query_port(ctx, 1, &pattr) == 0) {
            int gid_idx = find_rocev2_ipv4_gid(ctx, 1, -1);
            union ibv_gid g;
            memset(&g, 0, sizeof(g));
            int has_gid = (gid_idx >= 0 && ibv_query_gid(ctx, 1, gid_idx, &g) == 0);
            const char* state_str = (pattr.state == IBV_PORT_ACTIVE) ? "ACTIVE" : "DOWN";
            if (pattr.state == IBV_PORT_ACTIVE) active_count++;
            if (has_gid && g.raw[10] == 0xff && g.raw[11] == 0xff) {
                printf("  [%d] %-16s state=%-6s mtu=%u auto_gid=%d ipv4=%u.%u.%u.%u\n",
                       i, name, state_str, 128u << pattr.active_mtu, gid_idx,
                       g.raw[12], g.raw[13], g.raw[14], g.raw[15]);
            } else {
                printf("  [%d] %-16s state=%-6s mtu=%u auto_gid=%d\n",
                       i, name, state_str, 128u << pattr.active_mtu, gid_idx);
            }
        }
        ibv_close_device(ctx);
    }
    ibv_free_device_list(dev_list);
    return active_count;
}

void naizi_rdma_mesh_close(naizi_rdma_mesh_ctx_t* mesh) {
    if (!mesh) return;
    for (int n = 0; n < mesh->num_neighbors; ++n) {
        naizi_rdma_close(mesh->neighbors[n]);
    }
    free(mesh);
}

//============================================================================
//io_uring O_DIRECT Batched Async Reader (Zero Linux 7.0 64K Page Cache Bloat)
//============================================================================
struct naizi_uring_ctx {
    struct io_uring ring;
    uint32_t depth;
};

naizi_uring_ctx_t* naizi_uring_open(uint32_t queue_depth) {
    naizi_uring_ctx_t* c = (naizi_uring_ctx_t*)calloc(1, sizeof(naizi_uring_ctx_t));
    if (!c) return NULL;
    int ret = io_uring_queue_init(queue_depth, &c->ring, 0);
    if (ret < 0) {
        fprintf(stderr, "[NaiZi uring] io_uring_queue_init failed: %s\n", strerror(-ret));
        free(c);
        return NULL;
    }
    c->depth = queue_depth;
    return c;
}

static void naizi_uring_cancel_inflight(naizi_uring_ctx_t* ctx, uint32_t inflight) {
    struct io_uring_sqe* sqe = io_uring_get_sqe(&ctx->ring);
    if (sqe) {
        io_uring_prep_cancel(sqe, NULL, IORING_ASYNC_CANCEL_ALL | IORING_ASYNC_CANCEL_ANY);
        io_uring_sqe_set_data64(sqe, UINT64_MAX);
        (void)io_uring_submit(&ctx->ring);
    }
    struct __kernel_timespec drain_ts = { .tv_sec = 2, .tv_nsec = 0 };
    uint32_t budget = inflight + 2u;
    while (budget > 0) {
        struct io_uring_cqe* cqe = NULL;
        int rc = io_uring_wait_cqe_timeout(&ctx->ring, &cqe, &drain_ts);
        if (rc < 0 || !cqe) break;
        io_uring_cqe_seen(&ctx->ring, cqe);
        budget--;
    }
}

static int naizi_uring_wait_one_bounded(naizi_uring_ctx_t* ctx, struct io_uring_cqe** cqe_out, uint32_t inflight) {
    struct __kernel_timespec ts = { .tv_sec = NAIZI_URING_TIMEOUT_SEC, .tv_nsec = 0 };
    for (;;) {
        int ret = io_uring_wait_cqe_timeout(&ctx->ring, cqe_out, &ts);
        if (ret == -EINTR) continue;
        if (ret == -ETIME) {
            fprintf(stderr, "[NaiZi uring] FATAL: io_uring wait timed out (>%ds, inflight=%u); cancelling pending SQEs\n",
                    NAIZI_URING_TIMEOUT_SEC, inflight);
            naizi_uring_cancel_inflight(ctx, inflight);
            return -7;
        }
        return ret;
    }
}

//Continuous Sliding-Window io_uring Pipeline (keeps NVMe QD saturated without draining to 0!)
int naizi_uring_pread_batch(
    naizi_uring_ctx_t* ctx,
    int fd,
    const uint64_t* offsets,
    const uint32_t* lengths,
    void** bufs,
    uint32_t count
) {
    uint32_t next_sub = 0;
    uint32_t completed = 0;
    uint32_t inflight = 0;
    const uint32_t max_inflight = ctx->depth;

    while (completed < count) {
        uint32_t newly_queued = 0;
        while (next_sub < count && inflight < max_inflight) {
            struct io_uring_sqe* sqe = io_uring_get_sqe(&ctx->ring);
            if (!sqe) break;
            io_uring_prep_read(sqe, fd, bufs[next_sub], lengths[next_sub], offsets[next_sub]);
            io_uring_sqe_set_data64(sqe, (uint64_t)next_sub);
            next_sub++;
            inflight++;
            newly_queued++;
        }
        if (newly_queued > 0) {
            int ret = io_uring_submit(&ctx->ring);
            if (ret < 0) return ret;
        }

        struct io_uring_cqe* cqe = NULL;
        uint32_t reaped = 0;
        int first_err = 0;
        while (io_uring_peek_cqe(&ctx->ring, &cqe) == 0 && cqe != NULL) {
            int res = cqe->res;
            io_uring_cqe_seen(&ctx->ring, cqe);
            if (res < 0 && first_err == 0) first_err = res;
            completed++;
            inflight--;
            reaped++;
        }
        if (reaped == 0 && inflight > 0) {
            int ret = naizi_uring_wait_one_bounded(ctx, &cqe, inflight);
            if (ret < 0) return ret;
            int res = cqe->res;
            io_uring_cqe_seen(&ctx->ring, cqe);
            if (res < 0 && first_err == 0) first_err = res;
            completed++;
            inflight--;
        }
        if (first_err < 0) {
            while (inflight > 0) {
                if (naizi_uring_wait_one_bounded(ctx, &cqe, inflight) < 0) break;
                io_uring_cqe_seen(&ctx->ring, cqe);
                inflight--;
            }
            return first_err;
        }
    }
    return 0;
}

int naizi_uring_pread_batch_multifd(
    naizi_uring_ctx_t* ctx,
    const int* fds,
    const uint64_t* offsets,
    const uint32_t* lengths,
    void** bufs,
    uint32_t count
) {
    uint32_t next_sub = 0;
    uint32_t completed = 0;
    uint32_t inflight = 0;
    const uint32_t max_inflight = ctx->depth;

    while (completed < count) {
        uint32_t newly_queued = 0;
        while (next_sub < count && inflight < max_inflight) {
            struct io_uring_sqe* sqe = io_uring_get_sqe(&ctx->ring);
            if (!sqe) break;
            io_uring_prep_read(sqe, fds[next_sub], bufs[next_sub], lengths[next_sub], offsets[next_sub]);
            io_uring_sqe_set_data64(sqe, (uint64_t)next_sub);
            next_sub++;
            inflight++;
            newly_queued++;
        }
        if (newly_queued > 0) {
            int ret = io_uring_submit(&ctx->ring);
            if (ret < 0) return ret;
        }

        struct io_uring_cqe* cqe = NULL;
        uint32_t reaped = 0;
        int first_err = 0;
        while (io_uring_peek_cqe(&ctx->ring, &cqe) == 0 && cqe != NULL) {
            int res = cqe->res;
            io_uring_cqe_seen(&ctx->ring, cqe);
            if (res < 0 && first_err == 0) first_err = res;
            completed++;
            inflight--;
            reaped++;
        }
        if (reaped == 0 && inflight > 0) {
            int ret = naizi_uring_wait_one_bounded(ctx, &cqe, inflight);
            if (ret < 0) return ret;
            int res = cqe->res;
            io_uring_cqe_seen(&ctx->ring, cqe);
            if (res < 0 && first_err == 0) first_err = res;
            completed++;
            inflight--;
        }
        if (first_err < 0) {
            while (inflight > 0) {
                if (naizi_uring_wait_one_bounded(ctx, &cqe, inflight) < 0) break;
                io_uring_cqe_seen(&ctx->ring, cqe);
                inflight--;
            }
            return first_err;
        }
    }
    return 0;
}

void naizi_uring_close(naizi_uring_ctx_t* ctx) {
    if (!ctx) return;
    io_uring_queue_exit(&ctx->ring);
    free(ctx);
}

// ============================================================================
// 4-Node Switchless Dual-Rail 400GbE Bidirectional Ring (800GbE/node, 2-Hop!)
// ============================================================================

#define RING4_NUM_WORKERS 5 // 5 helper threads + 1 main poller thread = 6 Grace X925 NEON cores!

typedef struct {
    int op; // 0 = bf16_add_inplace, 1 = memcpy
    uint16_t* dst_a;
    const uint16_t* src_a;
    uint32_t n_a;
    uint16_t* dst_b;
    const uint16_t* src_b;
    uint32_t n_b;
} ring4_job_t;

struct naizi_ring4_ctx {
    int rank;
    int num_rails;
    void* uma_base;
    size_t uma_bytes;
    size_t rx_prev_off[2];
    size_t rx_next_off[2];
    size_t rx_opp_off[2];
    size_t relay_prev_off[2];
    size_t relay_next_off[2];
    int64_t opp_delta[2];        // remote_rx_opp[slot] - remote_rx_prev[slot] (for ctx->next)
    int64_t opp_delta_prev[2];   // remote_rx_opp[slot] - remote_rx_next[slot] (for ctx->prev)
    int64_t relay_prev_delta[2]; // remote_relay_prev[slot] - remote_rx_prev[slot] (for ctx->next)
    int64_t relay_next_delta[2]; // remote_relay_next[slot] - remote_rx_next[slot] (for ctx->prev)
    naizi_rdma_ctx_t* prev;        // 2 rails to (rank + 3) % 4
    naizi_rdma_ctx_t* next; // 2 rails to (rank + 1) % 4

    // Early-arrival CQE stash per link (0=prev, 1=next) & rail (0..1) so pipelined back-to-back seqs never drop CQEs!
    uint32_t early_imm[2][2][16];
    int early_cnt[2][2];

    // Lock-free persistent Grace X925 NEON worker pool (disjoint CPU cores + condvar idle park!)
    pthread_t workers[RING4_NUM_WORKERS];
    int num_workers_spawned;
    int pool_active;
    atomic_uint job_epoch;
    atomic_int stop_pool;
    atomic_int workers_done;
    atomic_int parked_workers;
    pthread_mutex_t wake_mu;
    pthread_cond_t wake_cv;
    ring4_job_t job;
};

static void neon8_bf16_add_range(uint16_t* dst, const uint16_t* src, uint32_t lo, uint32_t hi) {
    uint32_t i = lo;
#if defined(__aarch64__)
    const uint32x4_t c_bias = vdupq_n_u32(0x7FFFu);
    const uint32x4_t c_one  = vdupq_n_u32(1u);
    for (; i + 8 <= hi; i += 8) {
        uint16x8_t a16 = vld1q_u16(dst + i);
        uint16x8_t b16 = vld1q_u16(src + i);

        uint32x4_t al = vshlq_n_u32(vmovl_u16(vget_low_u16(a16)), 16);
        uint32x4_t bl = vshlq_n_u32(vmovl_u16(vget_low_u16(b16)), 16);
        uint32x4_t sl = vreinterpretq_u32_f32(vaddq_f32(vreinterpretq_f32_u32(al), vreinterpretq_f32_u32(bl)));
        uint32x4_t rl = vshrq_n_u32(vaddq_u32(sl, vaddq_u32(c_bias, vandq_u32(vshrq_n_u32(sl, 16), c_one))), 16);

        uint32x4_t ah = vshlq_n_u32(vmovl_u16(vget_high_u16(a16)), 16);
        uint32x4_t bh = vshlq_n_u32(vmovl_u16(vget_high_u16(b16)), 16);
        uint32x4_t sh = vreinterpretq_u32_f32(vaddq_f32(vreinterpretq_f32_u32(ah), vreinterpretq_f32_u32(bh)));
        uint32x4_t rh = vshrq_n_u32(vaddq_u32(sh, vaddq_u32(c_bias, vandq_u32(vshrq_n_u32(sh, 16), c_one))), 16);

        vst1q_u16(dst + i, vcombine_u16(vmovn_u32(rl), vmovn_u32(rh)));
    }
#endif
    for (; i < hi; ++i) {
        union { uint32_t u; float f; } ua, ub, uc;
        ua.u = (uint32_t)dst[i] << 16; ub.u = (uint32_t)src[i] << 16;
        uc.f = ua.f + ub.f;
        dst[i] = (uint16_t)((uc.u + 0x7FFFu + ((uc.u >> 16) & 1u)) >> 16);
    }
}

static void ring4_exec_slice(const ring4_job_t* j, int tid, int nthreads) {
    if (j->n_a > 0) {
        uint32_t chunk = ((j->n_a + (uint32_t)nthreads - 1u) / (uint32_t)nthreads + 7u) & ~7u;
        uint32_t lo = (uint32_t)tid * chunk;
        uint32_t hi = lo + chunk;
        if (hi > j->n_a) hi = j->n_a;
        if (lo < hi) {
            if (j->op == 0) neon8_bf16_add_range(j->dst_a, j->src_a, lo, hi);
            else memcpy(j->dst_a + lo, j->src_a + lo, (size_t)(hi - lo) * 2u);
        }
    }
    if (j->n_b > 0) {
        uint32_t chunk = ((j->n_b + (uint32_t)nthreads - 1u) / (uint32_t)nthreads + 7u) & ~7u;
        uint32_t lo = (uint32_t)tid * chunk;
        uint32_t hi = lo + chunk;
        if (hi > j->n_b) hi = j->n_b;
        if (lo < hi) {
            if (j->op == 0) neon8_bf16_add_range(j->dst_b, j->src_b, lo, hi);
            else memcpy(j->dst_b + lo, j->src_b + lo, (size_t)(hi - lo) * 2u);
        }
    }
}

typedef struct {
    naizi_ring4_ctx_t* ctx;
    int tid;
} ring4_worker_arg_t;

static void ring4_pin_neon_worker_core(int tid) {
    // Disjoint default core layout on 20-core Grace GB10:
    // Core 0=IRQ, Core 5=RDMA poller, Cores 6..9 & 15..19=Engram -> NEON reduce uses {1, 2, 3, 4, 10}.
    static const int kDefaultCores[RING4_NUM_WORKERS] = { 1, 2, 3, 4, 10 };
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu <= 1) return;
    int target = kDefaultCores[(tid - 1) % RING4_NUM_WORKERS];
    const char* env = getenv("NAIZI_RING4_NEON_CORES");
    if (env && env[0] != '\0') {
        int idx = 0;
        const char* p = env;
        while (*p) {
            char* end = NULL;
            long v = strtol(p, &end, 10);
            if (end == p) break;
            if (idx == (tid - 1)) {
                target = (int)v;
                break;
            }
            idx++;
            p = (*end == ',') ? (end + 1) : end;
        }
    }
    if (target < 0 || target >= (int)ncpu) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(target, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

static void* ring4_neon_worker_fn(void* arg) {
    ring4_worker_arg_t wa = *(ring4_worker_arg_t*)arg;
    free(arg);
    naizi_ring4_ctx_t* c = wa.ctx;
    const int tid = wa.tid;
    const int nthreads = RING4_NUM_WORKERS + 1;
    ring4_pin_neon_worker_core(tid);
    unsigned int seen = 0;
    uint32_t idle_spins = 0;
    while (!atomic_load_explicit(&c->stop_pool, memory_order_relaxed)) {
        unsigned int ep = atomic_load_explicit(&c->job_epoch, memory_order_acquire);
        if (ep != seen) {
            idle_spins = 0;
            ring4_exec_slice(&c->job, tid, nthreads);
            seen = ep;
            atomic_fetch_add_explicit(&c->workers_done, 1, memory_order_release);
        } else if (idle_spins < 200000u) {
            idle_spins++;
#if defined(__aarch64__)
            __asm__ volatile("yield");
#endif
        } else {
            pthread_mutex_lock(&c->wake_mu);
            atomic_fetch_add_explicit(&c->parked_workers, 1, memory_order_acq_rel);
            while (!atomic_load_explicit(&c->stop_pool, memory_order_acquire)
                   && atomic_load_explicit(&c->job_epoch, memory_order_acquire) == seen) {
                pthread_cond_wait(&c->wake_cv, &c->wake_mu);
            }
            atomic_fetch_sub_explicit(&c->parked_workers, 1, memory_order_release);
            pthread_mutex_unlock(&c->wake_mu);
            idle_spins = 0;
        }
    }
    return NULL;
}

static void ring4_parallel_pair_op(
    naizi_ring4_ctx_t* c, int op,
    uint16_t* dst_a, const uint16_t* src_a, uint32_t n_a,
    uint16_t* dst_b, const uint16_t* src_b, uint32_t n_b
) {
    if (!c->pool_active || (n_a + n_b) < 65536u) {
        ring4_job_t j = { op, dst_a, src_a, n_a, dst_b, src_b, n_b };
        ring4_exec_slice(&j, 0, 1);
        return;
    }
    c->job.op = op;
    c->job.dst_a = dst_a; c->job.src_a = src_a; c->job.n_a = n_a;
    c->job.dst_b = dst_b; c->job.src_b = src_b; c->job.n_b = n_b;
    atomic_store_explicit(&c->workers_done, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&c->job_epoch, 1u, memory_order_release);
    if (atomic_load_explicit(&c->parked_workers, memory_order_acquire) > 0) {
        pthread_mutex_lock(&c->wake_mu);
        pthread_cond_broadcast(&c->wake_cv);
        pthread_mutex_unlock(&c->wake_mu);
    }
    ring4_exec_slice(&c->job, 0, RING4_NUM_WORKERS + 1);
    while (atomic_load_explicit(&c->workers_done, memory_order_acquire) < RING4_NUM_WORKERS) {
#if defined(__aarch64__)
        __asm__ volatile("yield");
#endif
    }
}

static inline int ring4_post_single_rail_write_imm(
    naizi_rail_t* rail,
    int rid,
    uint64_t laddr,
    uint64_t raddr,
    uint32_t len,
    uint32_t imm,
    uint64_t wid
) {
    while (rail->tx_signaled_inflight >= 2) {
        int rc = drain_tx_cq_one(rail, rid);
        if (rc != 0) return rc;
    }
    const int do_sig = (rail->tx_unsignaled >= 31);
    if (do_sig) { rail->tx_unsignaled = 0; rail->tx_signaled_inflight++; }
    else { rail->tx_unsignaled++; }

    const uint32_t flags = (do_sig ? IBV_SEND_SIGNALED : 0u)
                         | ((len <= rail->max_inline) ? IBV_SEND_INLINE : 0u);
    if (rail->qpx) {
        ibv_wr_start(rail->qpx);
        rail->qpx->wr_id = wid;
        rail->qpx->wr_flags = flags;
        ibv_wr_rdma_write_imm(rail->qpx, rail->remote_rkey, raddr, imm);
        ibv_wr_set_sge(rail->qpx, rail->mr->lkey, laddr, len);
        if (ibv_wr_complete(rail->qpx) != 0) { perror("ring4 ibv_wr_complete"); return -1; }
    } else {
        struct ibv_sge sge = { laddr, len, rail->mr->lkey };
        struct ibv_send_wr wr;
        struct ibv_send_wr* bad = NULL;
        memset(&wr, 0, sizeof(wr));
        wr.wr_id = wid; wr.sg_list = &sge; wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.imm_data = imm; wr.send_flags = flags;
        wr.wr.rdma.remote_addr = raddr; wr.wr.rdma.rkey = rail->remote_rkey;
        if (ibv_post_send(rail->qp, &wr, &bad) != 0) { perror("ring4 ibv_post_send"); return -1; }
    }
    return 0;
}

static inline int ring4_post_write_imm(
    naizi_rdma_ctx_t* link,
    size_t local_off,
    uint64_t remote_base_addr,
    uint32_t bytes,
    uint32_t imm,
    uint32_t seq_for_rr
) {
    const int nr = link->num_rails;
    const uintptr_t lbase = (uintptr_t)link->uma_base + local_off;
    int active = (nr == 2 && bytes > link->dual_min_bytes) ? 2 : 1;
    uint32_t len0 = (active == 2) ? ((bytes / 2u) & ~63u) : bytes;
    if (len0 == 0) len0 = bytes;
    uint32_t off1 = len0;
    uint32_t len1 = bytes - len0;
    if (active == 2 && len1 == 0) active = 1;

    uint32_t roff[2] = { 0u, off1 };
    uint32_t rlen[2] = { len0, len1 };
    int ridx[2] = { (active == 1) ? (int)(seq_for_rr % (uint32_t)nr) : 0, 1 };

    for (int k = 0; k < active; ++k) {
        const int rid = ridx[k];
        const uint64_t laddr = (uint64_t)(lbase + roff[k]);
        const uint64_t raddr = remote_base_addr + roff[k];
        const uint64_t wid   = ((uint64_t)imm << 2) | (uint64_t)k;
        int rc = ring4_post_single_rail_write_imm(&link->rails[rid], rid, laddr, raddr, rlen[k], imm, wid);
        if (rc != 0) return rc;
    }
    return active;
}

static inline void ring4_stash_early(naizi_ring4_ctx_t* ctx, int dir, int rid, uint32_t imm) {
    int cnt = ctx->early_cnt[dir][rid];
    if (cnt < 16) {
        ctx->early_imm[dir][rid][cnt] = imm;
        ctx->early_cnt[dir][rid] = cnt + 1;
    } else {
        fprintf(stderr, "[NaiZi Ring4] WARN: early CQE stash overflow dir=%d rail=%d imm=0x%08x\n", dir, rid, imm);
    }
}

static inline int ring4_take_early(naizi_ring4_ctx_t* ctx, int dir, int rid, uint32_t expect_imm) {
    int cnt = ctx->early_cnt[dir][rid];
    for (int i = 0; i < cnt; ++i) {
        if (ctx->early_imm[dir][rid][i] == expect_imm) {
            ctx->early_imm[dir][rid][i] = ctx->early_imm[dir][rid][cnt - 1];
            ctx->early_cnt[dir][rid] = cnt - 1;
            return 1;
        }
    }
    return 0;
}

static inline int ring4_poll_rx_link(
    naizi_ring4_ctx_t* ctx,
    int dir,
    naizi_rdma_ctx_t* link,
    int active,
    const int ridx[2],
    uint32_t expect_imm1,
    uint32_t expect_imm2, // 0 if not expecting second imm
    int done1[2],
    int done2[2]
) {
    struct ibv_wc wc;
    for (int k = 0; k < active; ++k) {
        const int rid = ridx[k];
        if (!done1[k] && ring4_take_early(ctx, dir, rid, expect_imm1)) done1[k] = 1;
        if (expect_imm2 != 0u && !done2[k] && ring4_take_early(ctx, dir, rid, expect_imm2)) done2[k] = 1;
        if (done1[k] && (expect_imm2 == 0u || done2[k])) continue;
        naizi_rail_t* rail = &link->rails[rid];
        int n = ibv_poll_cq(rail->cq_rx, 1, &wc);
        if (n > 0) {
            if (wc.status != IBV_WC_SUCCESS) {
                naizi_log_wc_fault("ring4_poll_rx_link", dir, rid, rail->qp, &wc, n);
                return -6;
            }
            rail->rx_wr_ids[rail->rx_consumed++] = wc.wr_id;
            if (rail->rx_consumed >= NAIZI_RX_REPLENISH) {
                if (flush_recv_replenish(rail) != 0) {
                    naizi_log_wc_fault("ring4_poll_rx_link(replenish)", dir, rid, rail->qp, NULL, -8);
                    return -8;
                }
            }
            if (wc.imm_data == expect_imm1) done1[k] = 1;
            else if (expect_imm2 != 0u && wc.imm_data == expect_imm2) done2[k] = 1;
            else ring4_stash_early(ctx, dir, rid, wc.imm_data);
        } else if (n < 0) {
            naizi_log_wc_fault("ring4_poll_rx_link", dir, rid, rail->qp, NULL, n);
            return -5;
        }
    }
    return 0;
}

naizi_ring4_ctx_t* naizi_ring4_open(
    int rank,
    int num_rails,
    const char** prev_devs,
    const int* prev_gids,
    const char** next_devs,
    const int* next_gids,
    void* uma_host_ptr,
    size_t uma_bytes,
    size_t rx_prev0_off,
    size_t rx_prev1_off,
    size_t rx_next0_off,
    size_t rx_next1_off,
    size_t rx_opp0_off,
    size_t rx_opp1_off,
    naizi_rail_endpoint_t* out_prev_eps,
    naizi_rail_endpoint_t* out_next_eps
) {
    if (rank < 0 || rank > 3 || num_rails <= 0 || num_rails > NAIZI_MAX_RAILS) {
        fprintf(stderr, "[NaiZi Ring4] Invalid rank=%d or num_rails=%d\n", rank, num_rails);
        return NULL;
    }
    naizi_ring4_ctx_t* c = (naizi_ring4_ctx_t*)calloc(1, sizeof(naizi_ring4_ctx_t));
    if (!c) return NULL;
    c->rank = rank;
    c->num_rails = num_rails;
    c->uma_base = uma_host_ptr;
    c->uma_bytes = uma_bytes;
    c->rx_prev_off[0] = rx_prev0_off;
    c->rx_prev_off[1] = rx_prev1_off;
    c->rx_next_off[0] = rx_next0_off;
    c->rx_next_off[1] = rx_next1_off;
    c->rx_opp_off[0]  = rx_opp0_off;
    c->rx_opp_off[1]  = rx_opp1_off;
    c->opp_delta[0] = (int64_t)rx_opp0_off - (int64_t)rx_prev0_off;
    c->opp_delta[1] = (int64_t)rx_opp1_off - (int64_t)rx_prev1_off;
    c->opp_delta_prev[0] = (int64_t)rx_opp0_off - (int64_t)rx_next0_off;
    c->opp_delta_prev[1] = (int64_t)rx_opp1_off - (int64_t)rx_next1_off;
    {
        const size_t buf_sz = (rx_prev1_off > rx_prev0_off) ? (rx_prev1_off - rx_prev0_off) : 0u;
        if (buf_sz > 0u && uma_bytes < buf_sz * 15u) {
            fprintf(stderr, "[NaiZi Ring4] uma_bytes (%zu) < required 15*buf_sz (%zu)\n", uma_bytes, buf_sz * 15u);
            free(c);
            return NULL;
        }
        c->relay_prev_off[0] = buf_sz * 11u;
        c->relay_prev_off[1] = buf_sz * 12u;
        c->relay_next_off[0] = buf_sz * 13u;
        c->relay_next_off[1] = buf_sz * 14u;
        c->relay_prev_delta[0] = (int64_t)c->relay_prev_off[0] - (int64_t)rx_prev0_off;
        c->relay_prev_delta[1] = (int64_t)c->relay_prev_off[1] - (int64_t)rx_prev1_off;
        c->relay_next_delta[0] = (int64_t)c->relay_next_off[0] - (int64_t)rx_next0_off;
        c->relay_next_delta[1] = (int64_t)c->relay_next_off[1] - (int64_t)rx_next1_off;
    }

    // prev link's local RX buffers are rx_prev[0/1] (written by prev's next link!)
    c->prev = naizi_rdma_open(num_rails, prev_devs, prev_gids, uma_host_ptr, uma_bytes, rx_prev0_off, rx_prev1_off, out_prev_eps);
    if (!c->prev) { free(c); return NULL; }
    // next link's local RX buffers are rx_next[0/1] (written by next's prev link!)
    c->next = naizi_rdma_open(num_rails, next_devs, next_gids, uma_host_ptr, uma_bytes, rx_next0_off, rx_next1_off, out_next_eps);
    if (!c->next) { naizi_rdma_close(c->prev); free(c); return NULL; }

    atomic_init(&c->job_epoch, 0u);
    atomic_init(&c->stop_pool, 0);
    atomic_init(&c->workers_done, 0);
    atomic_init(&c->parked_workers, 0);
    pthread_mutex_init(&c->wake_mu, NULL);
    pthread_cond_init(&c->wake_cv, NULL);
    c->pool_active = 1;
    c->num_workers_spawned = 0;
    for (int i = 0; i < RING4_NUM_WORKERS; ++i) {
        ring4_worker_arg_t* wa = (ring4_worker_arg_t*)malloc(sizeof(ring4_worker_arg_t));
        if (!wa) { c->pool_active = 0; break; }
        wa->ctx = c;
        wa->tid = i + 1;
        if (pthread_create(&c->workers[i], NULL, ring4_neon_worker_fn, wa) != 0) {
            free(wa);
            c->pool_active = 0;
            break;
        }
        c->num_workers_spawned++;
    }
    if (c->num_workers_spawned < RING4_NUM_WORKERS) {
        c->pool_active = 0;
        if (c->num_workers_spawned > 0) {
            pthread_mutex_lock(&c->wake_mu);
            atomic_store_explicit(&c->stop_pool, 1, memory_order_release);
            pthread_cond_broadcast(&c->wake_cv);
            pthread_mutex_unlock(&c->wake_mu);
            for (int i = 0; i < c->num_workers_spawned; ++i) {
                pthread_join(c->workers[i], NULL);
            }
            c->num_workers_spawned = 0;
        }
    }
    return c;
}

int naizi_ring4_connect(
    naizi_ring4_ctx_t* ctx,
    const naizi_rail_endpoint_t* remote_prev_eps,
    const naizi_rail_endpoint_t* remote_next_eps
) {
    if (!ctx) return -1;
    int rc = naizi_rdma_connect(ctx->prev, remote_prev_eps);
    if (rc != 0) return rc;
    return naizi_rdma_connect(ctx->next, remote_next_eps);
}

int naizi_ring4_exchange_2hop(
    naizi_ring4_ctx_t* ctx,
    size_t tx_offset,
    size_t rx_prev_offset,
    uint32_t slot,
    uint32_t bytes,
    uint32_t seq
) {
    const uint32_t s = slot & 1u;
    const uint32_t imm1 = seq & 0x7FFFFFFFu;
    const uint32_t imm2 = imm1 | 0x80000000u;
    const int nr = ctx->num_rails;

    // HOP 1: Fire tx -> prev (rx_next) AND tx -> next (rx_prev) simultaneously over all 4 200GbE ports!
    int act_p = ring4_post_write_imm(ctx->prev, tx_offset, ctx->prev->rails[0].remote_rx_addr[s], bytes, imm1, imm1);
    if (act_p < 0) return act_p;
    int act_n = ring4_post_write_imm(ctx->next, tx_offset, ctx->next->rails[0].remote_rx_addr[s], bytes, imm1, imm1);
    if (act_n < 0) return act_n;

    int ridx[2] = { (act_p == 1) ? (int)(imm1 % (uint32_t)nr) : 0, 1 };
    const uint32_t half_b = (bytes / 2u) & ~63u;
    const uint32_t rem_b  = bytes - half_b;
    // Split Hop-2 across all 4 HCAs for >=16 KiB (M>=2 post_a/post_f) with early per-rail CW/CCW forwarding (-0.61 ms/step!)
    const int split_h2 = (bytes >= 16384u)
                      && (act_p == nr) && (act_n == nr)
                      && (nr == 1 || (half_b > ctx->prev->dual_min_bytes && rem_b > ctx->next->dual_min_bytes));
    const int per_rail_early_h2 = (nr == 2) && (act_p == 2) && (act_n == 2) && (bytes >= 16384u) && !split_h2;

    int p_h1[2] = {0, 0}, p_h2[2] = {0, 0};
    int n_h1[2] = {0, 0}, n_h2[2] = {0, 0};
    int hop2_cw_sent = 0;
    int hop2_ccw_sent = split_h2 ? 0 : 1;
    int early_cw_sent[2] = {0, 0};
    const uint64_t opp_remote_cw = (uint64_t)((int64_t)ctx->next->rails[0].remote_rx_addr[s] + ctx->opp_delta[s]);
    const uint64_t opp_remote_ccw = (uint64_t)((int64_t)ctx->prev->rails[0].remote_rx_addr[s] + ctx->opp_delta_prev[s]) + half_b;
    const uintptr_t lbase_prev = (uintptr_t)ctx->uma_base + rx_prev_offset;
    uint32_t polls = 0;
    uint64_t t0 = 0;

    for (;;) {
        int rc = ring4_poll_rx_link(ctx, 0, ctx->prev, act_p, ridx, imm1, imm2, p_h1, p_h2);
        if (rc != 0) return rc;
        rc = ring4_poll_rx_link(ctx, 1, ctx->next, act_n, ridx, imm1, split_h2 ? imm2 : 0u, n_h1, n_h2);
        if (rc != 0) return rc;

        if (per_rail_early_h2) {
            // Forward each rail's exact Hop-1 slice ([0..half_b) on rail 0, [half_b..bytes) on rail 1) the instant it arrives!
            if (!early_cw_sent[0] && p_h1[0]) {
                int rc2 = ring4_post_single_rail_write_imm(&ctx->next->rails[0], 0, (uint64_t)lbase_prev, opp_remote_cw, half_b, imm2, ((uint64_t)imm2 << 2));
                if (rc2 < 0) return rc2;
                early_cw_sent[0] = 1;
            }
            if (!early_cw_sent[1] && p_h1[1]) {
                int rc2 = ring4_post_single_rail_write_imm(&ctx->next->rails[1], 1, (uint64_t)(lbase_prev + half_b), opp_remote_cw + half_b, rem_b, imm2, ((uint64_t)imm2 << 2) | 1u);
                if (rc2 < 0) return rc2;
                early_cw_sent[1] = 1;
            }
            hop2_cw_sent = early_cw_sent[0] && early_cw_sent[1];
        } else {
            int prev_h1_done = (act_p == 1) ? p_h1[0] : (p_h1[0] && p_h1[1]);
            int next_h1_done_chk = (act_n == 1) ? n_h1[0] : (n_h1[0] && n_h1[1]);
            // Note: in split_h2 (bytes >= 8192), rail 0 of prev ALREADY carries exact [0..half_b) -> fire CW Hop-2 the instant p_h1[0] arrives!
            if (!hop2_cw_sent && (split_h2 ? p_h1[0] : prev_h1_done)) {
                int rc2 = ring4_post_write_imm(ctx->next, rx_prev_offset, opp_remote_cw, split_h2 ? half_b : bytes, imm2, imm1);
                if (rc2 < 0) return rc2;
                hop2_cw_sent = 1;
            }
            // And rail 1 of next ALREADY carries exact [half_b..bytes) -> fire CCW Hop-2 the instant n_h1[1] arrives!
            if (split_h2 && !hop2_ccw_sent && (nr == 2 ? n_h1[1] : next_h1_done_chk)) {
                int rc2 = ring4_post_write_imm(ctx->prev, ctx->rx_next_off[s] + half_b, opp_remote_ccw, rem_b, imm2, imm1);
                if (rc2 < 0) return rc2;
                hop2_ccw_sent = 1;
            }
        }
        int next_h1_done = (act_n == 1) ? n_h1[0] : (n_h1[0] && n_h1[1]);
        int prev_h1_all  = (act_p == 1) ? p_h1[0] : (p_h1[0] && p_h1[1]);
        int prev_h2_done = (act_p == 1) ? p_h2[0] : (p_h2[0] && p_h2[1]);
        int next_h2_done = split_h2 ? ((act_n == 1) ? n_h2[0] : (n_h2[0] && n_h2[1])) : 1;
        if (hop2_cw_sent && hop2_ccw_sent && prev_h1_all && prev_h2_done && next_h2_done && next_h1_done) break;

        if ((++polls & 4095u) == 0u) {
            uint64_t now = naizi_monotonic_ns();
            if (t0 == 0) t0 = now;
            else if (now - t0 > NAIZI_RDMA_TIMEOUT_NS) {
                fprintf(stderr, "[NaiZi Ring4] 2-hop exchange timeout (>15s) seq=%u split=%d cw=%d ccw=%d p1=%d,%d p2=%d,%d n1=%d,%d n2=%d,%d\n",
                        seq, split_h2, hop2_cw_sent, hop2_ccw_sent, p_h1[0], p_h1[1], p_h2[0], p_h2[1], n_h1[0], n_h1[1], n_h2[0], n_h2[1]);
                return -7;
            }
        }
    }
    return 0;
}

static int ring4_send_recv_pair(
    naizi_ring4_ctx_t* ctx,
    size_t cw_tx_off, uint32_t cw_bytes, uint32_t cw_rx_bytes,
    size_t ccw_tx_off, uint32_t ccw_bytes, uint32_t ccw_rx_bytes,
    uint32_t slot,
    uint32_t seq
) {
    const int nr = ctx->num_rails;
    const uint32_t s = slot & 1u;
    const uint32_t imm = seq & 0x7FFFFFFFu;
    int act_n = (cw_bytes > 0) ? ring4_post_write_imm(ctx->next, cw_tx_off, ctx->next->rails[0].remote_rx_addr[s], cw_bytes, imm, imm) : 0;
    if (act_n < 0) return act_n;
    int act_p = (ccw_bytes > 0) ? ring4_post_write_imm(ctx->prev, ccw_tx_off, ctx->prev->rails[0].remote_rx_addr[s], ccw_bytes, imm, imm) : 0;
    if (act_p < 0) return act_p;
    // Compute expected RX rail counts from the PEER's transmit byte length (cw_rx_bytes / ccw_rx_bytes),
    // preventing deadlocks when a tail chunk crosses dual_min_bytes (or is 0 bytes).
    const int exp_p = (cw_rx_bytes == 0u) ? 0 : ((nr >= 2 && cw_rx_bytes > ctx->prev->dual_min_bytes) ? 2 : 1);
    const int exp_n = (ccw_rx_bytes == 0u) ? 0 : ((nr >= 2 && ccw_rx_bytes > ctx->next->dual_min_bytes) ? 2 : 1);
    int ridx_p[2] = { (exp_p == 1) ? (int)(imm % (uint32_t)nr) : 0, 1 };
    int ridx_n[2] = { (exp_n == 1) ? (int)(imm % (uint32_t)nr) : 0, 1 };
    int dp[2] = { exp_p == 0, exp_p < 2 }, dn[2] = { exp_n == 0, exp_n < 2 }, dum[2] = {1, 1};
    uint32_t polls = 0; uint64_t t0 = 0;
    while (!(dp[0] && dp[1] && dn[0] && dn[1])) {
        if (exp_p > 0) { int rc = ring4_poll_rx_link(ctx, 0, ctx->prev, exp_p, ridx_p, imm, 0u, dp, dum); if (rc != 0) return rc; }
        if (exp_n > 0) { int rc = ring4_poll_rx_link(ctx, 1, ctx->next, exp_n, ridx_n, imm, 0u, dn, dum); if (rc != 0) return rc; }
        if ((++polls & 4095u) == 0u) {
            uint64_t now = naizi_monotonic_ns();
            if (t0 == 0) t0 = now;
            else if (now - t0 > NAIZI_RDMA_TIMEOUT_NS) return -7;
        }
    }
    return 0;
}

int naizi_ring4_allreduce_large_bf16(
    naizi_ring4_ctx_t* ctx,
    size_t data_offset,
    size_t rx_prev_offset,
    size_t rx_next_offset,
    uint32_t num_elems,
    uint32_t base_seq
) {
    // Dual-direction 4-chunk Ring AllReduce with 6-thread parallel Grace X925 NEON & ping-pong RX slots!
    // First half [0..half_el) runs CW (send next, recv prev); Second half [half_el..num_elems) runs CCW (send prev, recv next)!
    // Saturates ALL 4 200GbE ports (800GbE/node) simultaneously with ZERO inter-step RX overwrite race!
    (void)rx_prev_offset;
    (void)rx_next_offset;
    if (num_elems == 0) return 0;
    const uint32_t half_el = (num_elems / 2u) & ~7u;
    const uint32_t cw_chunk = ((half_el + 3u) / 4u + 7u) & ~7u;
    const uint32_t ccw_tot = num_elems - half_el;
    const uint32_t ccw_chunk = ((ccw_tot + 3u) / 4u + 7u) & ~7u;
    const int rank = ctx->rank;

    uint16_t* data = (uint16_t*)((uint8_t*)ctx->uma_base + data_offset);

    // Reduce-Scatter (3 steps, ping-ponging rx[0/1])
    for (int step = 0; step < 3; ++step) {
        const uint32_t s = (uint32_t)step & 1u;
        int cw_send_c  = (rank - step + 4) & 3;
        int cw_recv_c  = (rank - step - 1 + 4) & 3;
        int ccw_send_c = (rank + step) & 3;
        int ccw_recv_c = (rank + step + 1) & 3;

        uint32_t cw_s0 = (uint32_t)cw_send_c * cw_chunk;
        uint32_t cw_sn = (cw_s0 < half_el) ? ((half_el - cw_s0 < cw_chunk) ? (half_el - cw_s0) : cw_chunk) : 0u;
        uint32_t ccw_s0 = (uint32_t)ccw_send_c * ccw_chunk;
        uint32_t ccw_sn = (ccw_s0 < ccw_tot) ? ((ccw_tot - ccw_s0 < ccw_chunk) ? (ccw_tot - ccw_s0) : ccw_chunk) : 0u;

        uint32_t cw_r0 = (uint32_t)cw_recv_c * cw_chunk;
        uint32_t cw_rn = (cw_r0 < half_el) ? ((half_el - cw_r0 < cw_chunk) ? (half_el - cw_r0) : cw_chunk) : 0u;
        uint32_t ccw_r0 = (uint32_t)ccw_recv_c * ccw_chunk;
        uint32_t ccw_rn = (ccw_r0 < ccw_tot) ? ((ccw_tot - ccw_r0 < ccw_chunk) ? (ccw_tot - ccw_r0) : ccw_chunk) : 0u;

        int rc = ring4_send_recv_pair(
            ctx,
            data_offset + (size_t)cw_s0 * 2u, cw_sn * 2u, cw_rn * 2u,
            data_offset + (size_t)(half_el + ccw_s0) * 2u, ccw_sn * 2u, ccw_rn * 2u,
            s,
            base_seq + (uint32_t)step
        );
        if (rc != 0) return rc;

        const uint16_t* rx_p = (const uint16_t*)((const uint8_t*)ctx->uma_base + ctx->rx_prev_off[s]);
        const uint16_t* rx_n = (const uint16_t*)((const uint8_t*)ctx->uma_base + ctx->rx_next_off[s]);
        ring4_parallel_pair_op(ctx, 0, data + cw_r0, rx_p, cw_rn, data + half_el + ccw_r0, rx_n, ccw_rn);
    }

    // AllGather (3 steps, ping-ponging rx[0/1])
    for (int step = 0; step < 3; ++step) {
        const uint32_t s = (uint32_t)(step + 3) & 1u;
        int cw_send_c  = (rank + 1 - step + 4) & 3;
        int cw_recv_c  = (rank - step + 4) & 3;
        int ccw_send_c = (rank + 3 + step) & 3;
        int ccw_recv_c = (rank + 4 + step) & 3;

        uint32_t cw_s0 = (uint32_t)cw_send_c * cw_chunk;
        uint32_t cw_sn = (cw_s0 < half_el) ? ((half_el - cw_s0 < cw_chunk) ? (half_el - cw_s0) : cw_chunk) : 0u;
        uint32_t ccw_s0 = (uint32_t)ccw_send_c * ccw_chunk;
        uint32_t ccw_sn = (ccw_s0 < ccw_tot) ? ((ccw_tot - ccw_s0 < ccw_chunk) ? (ccw_tot - ccw_s0) : ccw_chunk) : 0u;

        uint32_t cw_r0 = (uint32_t)cw_recv_c * cw_chunk;
        uint32_t cw_rn = (cw_r0 < half_el) ? ((half_el - cw_r0 < cw_chunk) ? (half_el - cw_r0) : cw_chunk) : 0u;
        uint32_t ccw_r0 = (uint32_t)ccw_recv_c * ccw_chunk;
        uint32_t ccw_rn = (ccw_r0 < ccw_tot) ? ((ccw_tot - ccw_r0 < ccw_chunk) ? (ccw_tot - ccw_r0) : ccw_chunk) : 0u;

        int rc = ring4_send_recv_pair(
            ctx,
            data_offset + (size_t)cw_s0 * 2u, cw_sn * 2u, cw_rn * 2u,
            data_offset + (size_t)(half_el + ccw_s0) * 2u, ccw_sn * 2u, ccw_rn * 2u,
            s,
            base_seq + 3u + (uint32_t)step
        );
        if (rc != 0) return rc;

        const uint16_t* rx_p = (const uint16_t*)((const uint8_t*)ctx->uma_base + ctx->rx_prev_off[s]);
        const uint16_t* rx_n = (const uint16_t*)((const uint8_t*)ctx->uma_base + ctx->rx_next_off[s]);
        ring4_parallel_pair_op(ctx, 1, data + cw_r0, rx_p, cw_rn, data + half_el + ccw_r0, rx_n, ccw_rn);
    }
    return 0;
}


int naizi_ring4_reduce_scatter_2hop(
    naizi_ring4_ctx_t* ctx,
    size_t rs_tx_prev_off,
    size_t rs_tx_next_off,
    size_t rs_tx_opp_off,
    uint32_t slot,
    uint32_t slice_bytes,
    uint32_t seq
) {
    if (slice_bytes == 0u) return 0;
    const uint32_t s = slot & 1u;
    const int nr = ctx->num_rails;
    const uint32_t imm_dir  = seq & 0x3FFFFFFFu;
    const uint32_t imm_opp1 = imm_dir | 0x40000000u;
    const uint32_t imm_opp2 = imm_dir | 0x80000000u;

    const uint32_t half_b = (slice_bytes / 2u) & ~63u;
    const uint32_t rem_b  = slice_bytes - half_b;
    const int split_opp = (slice_bytes >= 32768u)
                       && (nr == 1 || (half_b > ctx->next->dual_min_bytes && rem_b > ctx->prev->dual_min_bytes));

    // Fire Hop-1 opposite relay FIRST so Hop-2 overlaps directly behind the direct neighbor transfers!
    const uint64_t next_relay_remote = (uint64_t)((int64_t)ctx->next->rails[0].remote_rx_addr[s] + ctx->relay_prev_delta[s]);
    const uint64_t prev_relay_remote = (uint64_t)((int64_t)ctx->prev->rails[0].remote_rx_addr[s] + ctx->relay_next_delta[s]);

    int act_o_cw = ring4_post_write_imm(ctx->next, rs_tx_opp_off, next_relay_remote, split_opp ? half_b : slice_bytes, imm_opp1, imm_dir);
    if (act_o_cw < 0) return act_o_cw;
    int act_o_ccw = split_opp
        ? ring4_post_write_imm(ctx->prev, rs_tx_opp_off + half_b, prev_relay_remote, rem_b, imm_opp1, imm_dir)
        : 0;
    if (act_o_ccw < 0) return act_o_ccw;

    // Fire Direct neighbor slices simultaneously on all 4 x 200GbE ports (800GbE!)
    int act_d_next = ring4_post_write_imm(ctx->next, rs_tx_next_off, ctx->next->rails[0].remote_rx_addr[s], slice_bytes, imm_dir, imm_dir);
    if (act_d_next < 0) return act_d_next;
    int act_d_prev = ring4_post_write_imm(ctx->prev, rs_tx_prev_off, ctx->prev->rails[0].remote_rx_addr[s], slice_bytes, imm_dir, imm_dir);
    if (act_d_prev < 0) return act_d_prev;

    int ridx_d[2] = { (act_d_next == 1) ? (int)(imm_dir % (uint32_t)nr) : 0, 1 };
    int ridx_o[2] = { (act_o_cw == 1) ? (int)(imm_dir % (uint32_t)nr) : 0, 1 };
    int p_dir[2] = {0, act_d_next < 2}, n_dir[2] = {0, act_d_prev < 2};
    int p_o1[2]  = {0, act_o_cw < 2},   p_o2[2]  = {0, act_o_cw < 2};
    int n_o1[2]  = {split_opp ? 0 : 1, (split_opp && act_o_ccw == 2) ? 0 : 1};
    int n_o2[2]  = {split_opp ? 0 : 1, (split_opp && act_o_ccw == 2) ? 0 : 1};
    int fwd_cw = 0, fwd_ccw = split_opp ? 0 : 1;
    // Drain any early-arrival CQEs for this seq stashed during the preceding pipelined seq!
    for (int k = 0; k < nr; ++k) {
        int slot_dp = (act_d_next == 1 && k == ridx_d[0]) ? 0 : k;
        int slot_op = (act_o_cw == 1 && k == ridx_o[0]) ? 0 : k;
        if (!p_dir[slot_dp] && ring4_take_early(ctx, 0, k, imm_dir))  p_dir[slot_dp] = 1;
        if (!p_o1[slot_op]  && ring4_take_early(ctx, 0, k, imm_opp1)) p_o1[slot_op]  = 1;
        if (!p_o2[slot_op]  && ring4_take_early(ctx, 0, k, imm_opp2)) p_o2[slot_op]  = 1;

        int slot_dn = (act_d_prev == 1 && k == ridx_d[0]) ? 0 : k;
        int slot_on = (act_o_ccw == 1 && k == ridx_o[0]) ? 0 : k;
        if (!n_dir[slot_dn] && ring4_take_early(ctx, 1, k, imm_dir))  n_dir[slot_dn] = 1;
        if (!n_o1[slot_on]  && ring4_take_early(ctx, 1, k, imm_opp1)) n_o1[slot_on]  = 1;
        if (!n_o2[slot_on]  && ring4_take_early(ctx, 1, k, imm_opp2)) n_o2[slot_on]  = 1;
    }
    uint32_t polls = 0;
    uint64_t t0 = 0;

    for (;;) {
        struct ibv_wc wc;
        for (int k = 0; k < nr; ++k) {
            // Poll ctx->prev RX (receives from prev's next link: imm_dir, imm_opp1, imm_opp2)
            naizi_rail_t* rp = &ctx->prev->rails[k];
            int n = ibv_poll_cq(rp->cq_rx, 1, &wc);
            if (n > 0) {
                if (wc.status != IBV_WC_SUCCESS) {
                    naizi_log_wc_fault("naizi_ring4_reduce_scatter_2hop", 0, k, rp->qp, &wc, n);
                    return -6;
                }
                rp->rx_wr_ids[rp->rx_consumed++] = wc.wr_id;
                if (rp->rx_consumed >= NAIZI_RX_REPLENISH && flush_recv_replenish(rp) != 0) {
                    naizi_log_wc_fault("naizi_ring4_reduce_scatter_2hop(replenish)", 0, k, rp->qp, NULL, -8);
                    return -8;
                }
                int slot_d = (act_d_next == 1 && k == ridx_d[0]) ? 0 : k;
                int slot_o = (act_o_cw == 1 && k == ridx_o[0]) ? 0 : k;
                if (wc.imm_data == imm_dir)       p_dir[slot_d] = 1;
                else if (wc.imm_data == imm_opp1) p_o1[slot_o]  = 1;
                else if (wc.imm_data == imm_opp2) p_o2[slot_o]  = 1;
                else                              ring4_stash_early(ctx, 0, k, wc.imm_data);
            } else if (n < 0) {
                naizi_log_wc_fault("naizi_ring4_reduce_scatter_2hop", 0, k, rp->qp, NULL, n);
                return -5;
            }

            // Poll ctx->next RX (receives from next's prev link: imm_dir, imm_opp1, imm_opp2)
            naizi_rail_t* rn = &ctx->next->rails[k];
            n = ibv_poll_cq(rn->cq_rx, 1, &wc);
            if (n > 0) {
                if (wc.status != IBV_WC_SUCCESS) {
                    naizi_log_wc_fault("naizi_ring4_reduce_scatter_2hop", 1, k, rn->qp, &wc, n);
                    return -6;
                }
                rn->rx_wr_ids[rn->rx_consumed++] = wc.wr_id;
                if (rn->rx_consumed >= NAIZI_RX_REPLENISH && flush_recv_replenish(rn) != 0) {
                    naizi_log_wc_fault("naizi_ring4_reduce_scatter_2hop(replenish)", 1, k, rn->qp, NULL, -8);
                    return -8;
                }
                int slot_d = (act_d_prev == 1 && k == ridx_d[0]) ? 0 : k;
                int slot_o = (act_o_ccw == 1 && k == ridx_o[0]) ? 0 : k;
                if (wc.imm_data == imm_dir)       n_dir[slot_d] = 1;
                else if (wc.imm_data == imm_opp1) n_o1[slot_o]  = 1;
                else if (wc.imm_data == imm_opp2) n_o2[slot_o]  = 1;
                else                              ring4_stash_early(ctx, 1, k, wc.imm_data);
            } else if (n < 0) {
                naizi_log_wc_fault("naizi_ring4_reduce_scatter_2hop", 1, k, rn->qp, NULL, n);
                return -5;
            }
        }

        if (!fwd_cw && p_o1[0] && p_o1[1]) {
            uint64_t opp_remote = (uint64_t)((int64_t)ctx->next->rails[0].remote_rx_addr[s] + ctx->opp_delta[s]);
            int rc2 = ring4_post_write_imm(ctx->next, ctx->relay_prev_off[s], opp_remote, split_opp ? half_b : slice_bytes, imm_opp2, imm_dir);
            if (rc2 < 0) return rc2;
            fwd_cw = 1;
        }
        if (split_opp && !fwd_ccw && n_o1[0] && n_o1[1]) {
            uint64_t opp_remote_p = (uint64_t)((int64_t)ctx->prev->rails[0].remote_rx_addr[s] + ctx->opp_delta_prev[s]) + half_b;
            int rc2 = ring4_post_write_imm(ctx->prev, ctx->relay_next_off[s], opp_remote_p, rem_b, imm_opp2, imm_dir);
            if (rc2 < 0) return rc2;
            fwd_ccw = 1;
        }
        if (fwd_cw && fwd_ccw && p_dir[0] && p_dir[1] && n_dir[0] && n_dir[1]
            && p_o2[0] && p_o2[1] && n_o2[0] && n_o2[1]) {
            break;
        }
        if ((++polls & 4095u) == 0u) {
            uint64_t now = naizi_monotonic_ns();
            if (t0 == 0) t0 = now;
            else if (now - t0 > NAIZI_RDMA_TIMEOUT_NS) {
                fprintf(stderr, "[NaiZi Ring4] RS 2-hop timeout (>15s) seq=%u bytes=%u fwd=%d,%d dir=%d,%d/%d,%d o1=%d,%d/%d,%d o2=%d,%d/%d,%d\n",
                        seq, slice_bytes, fwd_cw, fwd_ccw, p_dir[0], p_dir[1], n_dir[0], n_dir[1],
                        p_o1[0], p_o1[1], n_o1[0], n_o1[1], p_o2[0], p_o2[1], n_o2[0], n_o2[1]);
                return -7;
            }
        }
    }
    return 0;
}

void naizi_ring4_close(naizi_ring4_ctx_t* ctx) {
    if (!ctx) return;
    if (ctx->num_workers_spawned > 0) {
        pthread_mutex_lock(&ctx->wake_mu);
        atomic_store_explicit(&ctx->stop_pool, 1, memory_order_release);
        pthread_cond_broadcast(&ctx->wake_cv);
        pthread_mutex_unlock(&ctx->wake_mu);
        for (int i = 0; i < ctx->num_workers_spawned; ++i) {
            pthread_join(ctx->workers[i], NULL);
        }
        ctx->num_workers_spawned = 0;
        ctx->pool_active = 0;
    }
    pthread_cond_destroy(&ctx->wake_cv);
    pthread_mutex_destroy(&ctx->wake_mu);
    naizi_rdma_close(ctx->prev);
    naizi_rdma_close(ctx->next);
    free(ctx);
}
