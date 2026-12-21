#define _GNU_SOURCE
#include "naizi_ibv_bridge.h"

#include <infiniband/verbs.h>
#include <liburing.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <time.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define DGX_RDMA_TIMEOUT_NS (15ULL * 1000000000ULL) // 15s watchdog timeout (checked every 4096 polls -> 0ns hot overhead)

static inline uint64_t dgx_monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

#define DGX_RX_RING_DEPTH 128
#define DGX_RX_REPLENISH  32
#define DGX_CQ_DEPTH      256
#define DGX_MAX_INLINE    512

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
    uint32_t            max_inline;
    uint32_t            remote_rkey;
    uint64_t            remote_rx_addr[2];
    uint32_t            tx_unsignaled;
    uint32_t            tx_signaled_inflight;
    uint32_t            rx_consumed;
    uint64_t            rx_wr_ids[DGX_RX_REPLENISH];
} dgx_rail_t;

struct dgx_rdma_ctx {
    int        num_rails;
    uint32_t   dual_min_bytes;
    void*      uma_base;
    size_t     uma_bytes;
    dgx_rail_t rails[DGX_MAX_RAILS];
};

static int post_one_recv(dgx_rail_t* r, uint64_t wr_id) {
    struct ibv_recv_wr wr;
    struct ibv_recv_wr* bad_wr = NULL;
    memset(&wr, 0, sizeof(wr));
    wr.wr_id = wr_id;
    wr.num_sge = 0; //RDMA_WRITE_WITH_IMM consumes a 0-SGE recv WR!
    return ibv_post_recv(r->qp, &wr, &bad_wr);
}

static int flush_recv_replenish(dgx_rail_t* r) {
    uint32_t cnt = r->rx_consumed;
    if (cnt == 0) return 0;
    struct ibv_recv_wr wrs[DGX_RX_REPLENISH];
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

static int drain_tx_cq_one(dgx_rail_t* rail, int rail_id) {
    struct ibv_wc wc;
    uint32_t polls = 0;
    uint64_t t0 = 0;
    for (;;) {
        int n = ibv_poll_cq(rail->cq_tx, 1, &wc);
        if (n > 0) {
            if (wc.status != IBV_WC_SUCCESS) {
                fprintf(stderr, "[NaiZi RDMA] TX WC error status=%d (%s) on rail %d\n",
                        wc.status, ibv_wc_status_str(wc.status), rail_id);
                return -4;
            }
            if (rail->tx_signaled_inflight > 0) rail->tx_signaled_inflight--;
            return 0;
        } else if (n < 0) {
            return -5;
        }
        if ((++polls & 4095u) == 0u) {
            uint64_t now = dgx_monotonic_ns();
            if (t0 == 0) t0 = now;
            else if (now - t0 > DGX_RDMA_TIMEOUT_NS) {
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

dgx_rdma_ctx_t* dgx_rdma_open(
    int num_rails,
    const char** dev_names,
    const int* gid_indices,
    void* uma_host_ptr,
    size_t uma_bytes,
    size_t rx0_offset,
    size_t rx1_offset,
    dgx_rail_endpoint_t* out_local_eps
) {
    if (num_rails < 1 || num_rails > DGX_MAX_RAILS) return NULL;
    int num_devs = 0;
    struct ibv_device** dev_list = ibv_get_device_list(&num_devs);
    if (!dev_list) {
        perror("ibv_get_device_list");
        return NULL;
    }

    dgx_rdma_ctx_t* out = (dgx_rdma_ctx_t*)calloc(1, sizeof(dgx_rdma_ctx_t));
    out->num_rails = num_rails;
    out->dual_min_bytes = 16384; //single-rail for <=16KB (M=1 = 10KB!) halves WQE/CQ overhead!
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
            dgx_rdma_close(out);
            return NULL;
        }

        dgx_rail_t* rail = &out->rails[r];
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
        if (!rail->mr) { perror("ibv_reg_mr (UMA pinned)"); goto fail; }

        rail->cq_tx = ibv_create_cq(rail->ctx, DGX_CQ_DEPTH, NULL, NULL, 0);
        rail->cq_rx = ibv_create_cq(rail->ctx, DGX_CQ_DEPTH, NULL, NULL, 0);
        if (!rail->cq_tx || !rail->cq_rx) { perror("ibv_create_cq"); goto fail; }

        //Extended QP (ibv_create_qp_ex + ibv_wr_*) for zero-lock direct BlueFlame WQE building!
        uint32_t try_inline[3] = { 924, DGX_MAX_INLINE, 256 };
        rail->qp = NULL;
        rail->qpx = NULL;
        rail->max_inline = 256;
        for (int ti = 0; ti < 3 && !rail->qp; ++ti) {
            struct ibv_qp_init_attr_ex qpx_attr;
            memset(&qpx_attr, 0, sizeof(qpx_attr));
            qpx_attr.send_cq = rail->cq_tx;
            qpx_attr.recv_cq = rail->cq_rx;
            qpx_attr.qp_type = IBV_QPT_RC;
            qpx_attr.cap.max_send_wr  = DGX_CQ_DEPTH;
            qpx_attr.cap.max_recv_wr  = DGX_RX_RING_DEPTH;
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
            qp_attr.cap.max_send_wr  = DGX_CQ_DEPTH;
            qp_attr.cap.max_recv_wr  = DGX_RX_RING_DEPTH;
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

        dgx_rail_endpoint_t* ep = &out_local_eps[r];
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
    dgx_rdma_close(out);
    return NULL;
}

int dgx_rdma_connect(
    dgx_rdma_ctx_t* ctx,
    const dgx_rail_endpoint_t* remote_eps
) {
    for (int r = 0; r < ctx->num_rails; ++r) {
        dgx_rail_t* rail = &ctx->rails[r];
        const dgx_rail_endpoint_t* rem = &remote_eps[r];
        rail->remote_rkey       = rem->rkey;
        rail->remote_rx_addr[0] = rem->rx0_addr;
        rail->remote_rx_addr[1] = rem->rx1_addr;

        //Pre-post recv ring BEFORE RTR
        for (int i = 0; i < DGX_RX_RING_DEPTH; ++i) {
            if (post_one_recv(rail, (uint64_t)i) != 0) {
                perror("ibv_post_recv(init)");
                return -1;
            }
        }

        struct ibv_qp_attr rtr;
        memset(&rtr, 0, sizeof(rtr));
        rtr.qp_state              = IBV_QPS_RTR;
        rtr.path_mtu              = IBV_MTU_4096;
        rtr.dest_qp_num           = rem->qpn;
        rtr.rq_psn                = rem->psn;
        rtr.max_dest_rd_atomic    = 16;
        rtr.min_rnr_timer         = 12;
        rtr.ah_attr.is_global     = 1;
        rtr.ah_attr.dlid          = rem->lid;
        rtr.ah_attr.sl            = 0;
        rtr.ah_attr.src_path_bits = 0;
        rtr.ah_attr.port_num      = 1;
        rtr.ah_attr.grh.sgid_index = (uint8_t)rail->gid_index;
        rtr.ah_attr.grh.hop_limit  = 1;
        rtr.ah_attr.grh.traffic_class = 0;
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
        rts.timeout       = 14;
        rts.retry_cnt     = 7;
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

int dgx_rdma_exchange(
    dgx_rdma_ctx_t* ctx,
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
        dgx_rail_t* rail = &ctx->rails[rid];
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
            dgx_rail_t* rail = &ctx->rails[rid];
            int n = ibv_poll_cq(rail->cq_rx, 1, &wc);
            if (n > 0) {
                if (wc.status != IBV_WC_SUCCESS) {
                    fprintf(stderr, "[NaiZi RDMA] RX WC error status=%d (%s) on rail %d\n",
                            wc.status, ibv_wc_status_str(wc.status), rid);
                    return -2;
                }
                //Batch-replenish 32 recv WRs at once (-97% RQ doorbell MMIO!)
                rail->rx_wr_ids[rail->rx_consumed++] = wc.wr_id;
                if (rail->rx_consumed >= DGX_RX_REPLENISH) {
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
            uint64_t now = dgx_monotonic_ns();
            if (t0 == 0) t0 = now;
            else if (now - t0 > DGX_RDMA_TIMEOUT_NS) {
                fprintf(stderr, "[NaiZi RDMA] RX exchange timeout (>15s) seq=%u bytes=%u\n", seq, bytes);
                return -7;
            }
        }
    }
    return 0;
}

static int dgx_rdma_onesided_op(
    dgx_rdma_ctx_t* ctx,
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
            dgx_rail_t* rail = &ctx->rails[k];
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
        }
        done += len0 + len1;
    }
    return 0;
}

int dgx_rdma_onesided_write(
    dgx_rdma_ctx_t* ctx,
    size_t local_offset,
    size_t remote_offset,
    size_t bytes
) {
    return dgx_rdma_onesided_op(ctx, IBV_WR_RDMA_WRITE, local_offset, remote_offset, bytes);
}

int dgx_rdma_onesided_read(
    dgx_rdma_ctx_t* ctx,
    size_t local_offset,
    size_t remote_offset,
    size_t bytes
) {
    return dgx_rdma_onesided_op(ctx, IBV_WR_RDMA_READ, local_offset, remote_offset, bytes);
}

void dgx_rdma_close(dgx_rdma_ctx_t* ctx) {
    if (!ctx) return;
    for (int r = 0; r < ctx->num_rails; ++r) {
        dgx_rail_t* rail = &ctx->rails[r];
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
struct dgx_rdma_mesh_ctx {
    int rank;
    int world_size;
    int num_rails;
    int num_neighbors; // 1 for world_size==2 (P2P); 2 for world_size>=3 (next=0, prev=1)
    dgx_rdma_ctx_t* neighbors[2];
};

dgx_rdma_mesh_ctx_t* dgx_rdma_mesh_open(
    int rank,
    int world_size,
    int num_rails,
    const char** dev_names,
    const int* gid_indices,
    void* uma_host_ptr,
    size_t uma_bytes,
    size_t rx0_offset,
    size_t rx1_offset,
    dgx_rail_endpoint_t* out_neighbor_eps
) {
    if (world_size < 2 || world_size > DGX_MAX_PEERS || rank < 0 || rank >= world_size) {
        return NULL;
    }
    dgx_rdma_mesh_ctx_t* m = (dgx_rdma_mesh_ctx_t*)calloc(1, sizeof(dgx_rdma_mesh_ctx_t));
    if (!m) return NULL;
    m->rank = rank;
    m->world_size = world_size;
    m->num_rails = num_rails;
    m->num_neighbors = (world_size == 2) ? 1 : 2;
    for (int n = 0; n < m->num_neighbors; ++n) {
        m->neighbors[n] = dgx_rdma_open(
            num_rails, dev_names, gid_indices,
            uma_host_ptr, uma_bytes, rx0_offset, rx1_offset,
            out_neighbor_eps + (size_t)n * (size_t)num_rails
        );
        if (!m->neighbors[n]) {
            dgx_rdma_mesh_close(m);
            return NULL;
        }
    }
    return m;
}

int dgx_rdma_mesh_connect(
    dgx_rdma_mesh_ctx_t* mesh,
    const dgx_rail_endpoint_t* remote_neighbor_eps
) {
    if (!mesh) return -1;
    for (int n = 0; n < mesh->num_neighbors; ++n) {
        int rc = dgx_rdma_connect(
            mesh->neighbors[n],
            remote_neighbor_eps + (size_t)n * (size_t)mesh->num_rails
        );
        if (rc != 0) return rc;
    }
    return 0;
}

int dgx_rdma_mesh_ring_step(
    dgx_rdma_mesh_ctx_t* mesh,
    size_t local_tx_offset,
    uint32_t recv_slot,
    uint32_t bytes,
    uint32_t seq
) {
    if (!mesh) return -1;
    if (mesh->num_neighbors == 1) {
        //TP=2: direct 1-hop zero-copy fast path
        return dgx_rdma_exchange(mesh->neighbors[0], local_tx_offset, recv_slot, bytes, seq);
    }
    //TP=4/8 Ring step: post RDMA_WRITE_WITH_IMM to ring_next (neighbors[0]), poll RX from ring_prev (neighbors[1])
    dgx_rdma_ctx_t* tx_ctx = mesh->neighbors[0];
    dgx_rdma_ctx_t* rx_ctx = mesh->neighbors[1];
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
        dgx_rail_t* rail = &tx_ctx->rails[rid];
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
            dgx_rail_t* rail = &rx_ctx->rails[rid];
            int n = ibv_poll_cq(rail->cq_rx, 1, &wc);
            if (n > 0) {
                if (wc.status != IBV_WC_SUCCESS) return -2;
                rail->rx_wr_ids[rail->rx_consumed++] = wc.wr_id;
                if (rail->rx_consumed >= DGX_RX_REPLENISH && flush_recv_replenish(rail) != 0) return -6;
                rx_done[k] = 1;
                total_rx++;
            } else if (n < 0) {
                return -3;
            }
        }
        if (total_rx < active_rails && ((++polls & 4095u) == 0u)) {
            uint64_t now = dgx_monotonic_ns();
            if (t0 == 0) t0 = now;
            else if (now - t0 > DGX_RDMA_TIMEOUT_NS) return -7;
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

int dgx_rdma_mesh_allreduce_bf16(
    dgx_rdma_mesh_ctx_t* mesh,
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
        int rc = dgx_rdma_mesh_ring_step(mesh, data_offset, slot, bytes, base_seq);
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
        int rc = dgx_rdma_mesh_ring_step(mesh, data_offset + (size_t)s_lo * 2u, slot, xfer_bytes, seq);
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
        int rc = dgx_rdma_mesh_ring_step(mesh, data_offset + (size_t)s_lo * 2u, slot, xfer_bytes, seq);
        if (rc != 0) return rc;
        if (r_cnt > 0) {
            memcpy(base + data_offset + (size_t)r_lo * 2u, base + rx_offs[slot], (size_t)r_cnt * 2u);
        }
        seq++;
    }
    return 0;
}

int dgx_rdma_mesh_allgather(
    dgx_rdma_mesh_ctx_t* mesh,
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
        int rc = dgx_rdma_mesh_ring_step(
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

int dgx_rdma_probe_devices(void) {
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

void dgx_rdma_mesh_close(dgx_rdma_mesh_ctx_t* mesh) {
    if (!mesh) return;
    for (int n = 0; n < mesh->num_neighbors; ++n) {
        dgx_rdma_close(mesh->neighbors[n]);
    }
    free(mesh);
}

//============================================================================
//io_uring O_DIRECT Batched Async Reader (Zero Linux 7.0 64K Page Cache Bloat)
//============================================================================
struct dgx_uring_ctx {
    struct io_uring ring;
    uint32_t depth;
};

dgx_uring_ctx_t* dgx_uring_open(uint32_t queue_depth) {
    dgx_uring_ctx_t* c = (dgx_uring_ctx_t*)calloc(1, sizeof(dgx_uring_ctx_t));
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

//Continuous Sliding-Window io_uring Pipeline (keeps NVMe QD saturated without draining to 0!)
int dgx_uring_pread_batch(
    dgx_uring_ctx_t* ctx,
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
        uint32_t min_wait = (inflight > 32 && next_sub < count) ? 16 : ((next_sub == count) ? inflight : 1);
        int ret = io_uring_submit_and_wait(&ctx->ring, min_wait);
        if (ret < 0) return ret;

        struct io_uring_cqe* cqe = NULL;
        uint32_t reaped = 0;
        while (io_uring_peek_cqe(&ctx->ring, &cqe) == 0 && cqe != NULL) {
            int res = cqe->res;
            io_uring_cqe_seen(&ctx->ring, cqe);
            if (res < 0) return res;
            completed++;
            inflight--;
            reaped++;
        }
        if (reaped == 0 && inflight > 0) {
            ret = io_uring_wait_cqe(&ctx->ring, &cqe);
            if (ret < 0) return ret;
            int res = cqe->res;
            io_uring_cqe_seen(&ctx->ring, cqe);
            if (res < 0) return res;
            completed++;
            inflight--;
        }
        (void)newly_queued;
    }
    return 0;
}

int dgx_uring_pread_batch_multifd(
    dgx_uring_ctx_t* ctx,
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
        while (next_sub < count && inflight < max_inflight) {
            struct io_uring_sqe* sqe = io_uring_get_sqe(&ctx->ring);
            if (!sqe) break;
            io_uring_prep_read(sqe, fds[next_sub], bufs[next_sub], lengths[next_sub], offsets[next_sub]);
            io_uring_sqe_set_data64(sqe, (uint64_t)next_sub);
            next_sub++;
            inflight++;
        }
        uint32_t min_wait = (inflight > 32 && next_sub < count) ? 16 : ((next_sub == count) ? inflight : 1);
        int ret = io_uring_submit_and_wait(&ctx->ring, min_wait);
        if (ret < 0) return ret;

        struct io_uring_cqe* cqe = NULL;
        uint32_t reaped = 0;
        while (io_uring_peek_cqe(&ctx->ring, &cqe) == 0 && cqe != NULL) {
            int res = cqe->res;
            io_uring_cqe_seen(&ctx->ring, cqe);
            if (res < 0) return res;
            completed++;
            inflight--;
            reaped++;
        }
        if (reaped == 0 && inflight > 0) {
            ret = io_uring_wait_cqe(&ctx->ring, &cqe);
            if (ret < 0) return ret;
            int res = cqe->res;
            io_uring_cqe_seen(&ctx->ring, cqe);
            if (res < 0) return res;
            completed++;
            inflight--;
        }
    }
    return 0;
}

void dgx_uring_close(dgx_uring_ctx_t* ctx) {
    if (!ctx) return;
    io_uring_queue_exit(&ctx->ring);
    free(ctx);
}
