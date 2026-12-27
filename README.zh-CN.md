<p align="center">
  <img src="assets/naizi_logo.png" alt="NaiZi Logo" width="180" />
</p>

<h1 align="center">NaiZi v1.4.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <strong>100% 原生无损 · 纯 Rust + Blackwell <code>sm_121a</code> 分布式大语言模型与多模态推理引擎，专为 NVIDIA DGX Spark (GB10) + ConnectX-7 RoCEv2 集群打造</strong>
</p>

<p align="center">
  <a href="https://github.com/ZackO2o/NaiZi/actions/workflows/ci.yml"><img src="https://github.com/ZackO2o/NaiZi/actions/workflows/ci.yml/badge.svg" alt="CI Quality Gate" /></a>
  <img src="https://img.shields.io/badge/正式版-v1.4.0-22d3ee?style=flat-square" alt="Release v1.4.0" />
  <img src="https://img.shields.io/badge/SparkIndex_P5-85.3_默认_%7C_83.5_严格BF16-10b981?style=flat-square" alt="SparkIndex P5: 85.3 / 83.5" />
  <img src="https://img.shields.io/badge/Quality-12%2F12_(16.0%2F16.0)-10b981?style=flat-square" alt="Quality 12/12 (16.0/16.0)" />
  <img src="https://img.shields.io/badge/开源协议-MITNC--1.0-a855f7?style=flat-square" alt="MITNC-1.0 License" />
  <img src="https://img.shields.io/badge/精度契约-100%25_原生无损-10b981?style=flat-square" alt="100% Native Zero-Loss" />
  <img src="https://img.shields.io/badge/GPU_锁频-2200_MHz-06b6d4?style=flat-square" alt="2200 MHz Locked" />
  <img src="https://img.shields.io/badge/冷预填峰值-17%2C521_默认_%7C_15%2C429_严格BF16-06b6d4?style=flat-square" alt="17,521 / 15,429 Cold Prefill" />
  <img src="https://img.shields.io/badge/16并发吞吐-660.0_tok%2Fs-f59e0b?style=flat-square" alt="660.0 tok/s C16 Swarm" />
  <img src="https://img.shields.io/badge/362K下短请求-340.7_ms-10b981?style=flat-square" alt="340.7 ms Short TTFT" />
  <img src="https://img.shields.io/badge/SASS_零溢出-全算子_0--Spill-f59e0b?style=flat-square" alt="0-Spill SASS Verified" />
  <img src="https://img.shields.io/badge/零_Python-纯_Rust_%2B_CUDA-06b6d4?style=flat-square" alt="Pure Rust + CUDA" />
  <img src="https://img.shields.io/badge/原生上下文-100万_Token-a855f7?style=flat-square" alt="1M Context" />
</p>

<p align="center">
  <img src="assets/naizi_v1_0_benchmarks.jpg" alt="NaiZi v1.0.0 真机实测认证全景图" width="100%" />
</p>

---

## 1. 一眼看懂核心性能（`4× NVIDIA DGX Spark GB10 · 全程锁定 2200 MHz · 800GbE ConnectX-7`）

> **一句话看懂 NaiZi 有多强**：传统方案往往靠有损压缩换速度，或者一遇到超长代码库就把所有用户卡死。**NaiZi** 零 Python、直接读取 Hugging Face 官方原版无损权重，在 4 台紧凑型桌面 GB10 节点全程恒温锁频 **`2200 MHz`** 的条件下，跑出数据中心级的吞吐与毫秒级响应。

| 核心能力 | 真机实测成绩 | 通俗换算（普通人一眼秒懂） | 专业测试口径与实证 |
| :--- | :---: | :--- | :--- |
| **SparkModelBench Protocol 5 (`2200 MHz`)** | **`85.3` / `83.5` (`--strict`)** | **质量 `12/12` 全通 · 严格 BF16 NLL `0.87075` · `Unchanged` + `Full Features`** | 默认模式 `v1.2.0`（`85.3`）；`--strict` 严格纯 BF16 **`v1.4.0`**（`2c05735`，**`83.5`**，**128K 冷预填 `15,429 tok/s` 暴涨 +30.5%**，`6/6` + `8/8` 推理模式全通） |
| **冷启动长文阅读 (`cached=0`)** | **`17,512` / `15,429` (`--strict`)** | 从零读完一本 **2.5 万字中篇小说仅需 `1.95–2.20 秒`**（零缓存） | 默认 `128K` **`17,512`** · 严格 BF16 `v1.4.0`：`8K` **`11,809`** · `32K` **`14,878`** · `64K` **`15,301`** · `128K` **`15,429`** · `256K` **`15,330 tok/s`** |
| **多人高并发集群 (`C2 → C24`)** | **`660.0 tok/s`** | 4 台桌面机同时供 **8–16 位开发者写代码**，每人稳享 **`44+ tok/s`** | Protocol 5 `C1/C2/C4/C8` **`115.3 / 153.7 / 207.7 / 307.1`**（`7.3` 第一）· `C=16` 峰值 **`660.0`** · `C=24+RST` **`271.8`** |
| **单人实时打字速度 (`C=1`)** | **`133–142 tok/s`** | 比人眼阅读速度快 **`3–4 倍`**，JSON、代码与长思考丝滑直出 | Protocol 5 `varied-v1`（原版）：代码 **`102.2`** · 散文 **`72.8`** · 结构化 **`133.1`**（`5/5` 全通）· 交错 C4 **`14.98 s`**（R3 **`14.42 s`**） |
| **长上下文瞬时记忆复现** | **`30.47M tok/s`** | 再次读取 **`13.1万–65.4万` Token 超长文档只需 `4–120 ms`** | `128K` 热命中 **`4.3 ms`**（`30.47M tok/s`）· `256K` **`10.8 ms`**（`24.3M tok/s`）· `654K` **`120.4 ms`** |
| **重载下绝不卡顿（短请求抢占）** | **`340.7 ms` P50** | 哪怕别人正在灌入 **36 万 Token 代码库**，你的短提问依然 **`0.34 秒` 秒回** | `361,879` Token 冷预填期间并发 `16/16` 短请求全通 · 交错 C4 最大可见间隙 **`1.23 s`**（`TTFT 1.16..1.73 s`） |
| **原生 32 层 BF16 视觉理解** | **`95.4 ms` 二轮** | 同一张图多轮追问 **不到 `0.1 秒`** 响应（提速 **`4.8×`**），跨图零串扰 | 首轮冷启 `459.4 ms` → 二轮温命中 **`95.4 ms`**（`92.7%` KV 命中）· `0%` 跨图冲突 |
| **100% 原生无损 & 7×24 稳态** | **全算子 `0-Spill`** | 与官方原版权重 **零精度损失**，长期高压零内存泄漏、零网口丢包 | Prompt NLL **`0.86942`** / **`0.87075`**（`--strict`，`0` non-finite）· **`24/24`** 2-hop 针测 · `0` `LDL/STL` · `0 B` Swap · `0` CX-7 错包 |

---

## 2. 核心架构亮点

**NaiZi** 是从零原创打造的轻量化、**零 Python**、**100% 原生无损**分布式大语言模型与多模态推理引擎，由 **10 个纯 Rust Crate** 与 **手写 Blackwell `sm_121a` CUDA 内核**（`libibverbs` + `io_uring`）构建，专为 **NVIDIA DGX Spark (GB10) Grace-Blackwell 统一内存（UMA）+ ConnectX-7 RoCEv2** 集群深度优化。

引擎直接读取磁盘上的 **Hugging Face 官方原版无损 `safetensors` 权重**（`deepseek-ai/DeepSeek-V4.1-Flash-1214`）——**无需第三方转换格式**、**不做激活 FP4 有损近似**、**100% 完整 Top-6 MoE 路由**。

- **100% 原生无损数值契约 & 双模型零损共存**：原生 Block-32 MXFP8 Attention/Shared MLP、MXFP4 384 专家 MoE、精确 BF16 LM Head、FP64 精度归约 RoPE（直达 `100 万` 上下文）、`189 GiB` 原生 FP8 Engram 与 `32L` BF16 视觉编码器；单集群可同时挂载官方原版权重与运行时隔离 BF16 LoRA，预填吞吐 **`1.00×` 持平**。
- **Blackwell `sm_121a` 零溢出算子库（Native TP4 + 紧凑 TP2 EXL3 全零溢出）**：64-Head 纯 BF16 `ldmatrix.x4` SP4 FlashAttention（`--strict` 预填提速 **+30.5%** 至 `15,429 tok/s`）、单遍 `M<=23` 0-ULP SMEM Tier-1 HFMA2 MoE、Hybrid TC (`M>=24, hot>=3`)、Ring-4 800GbE SP4 多片乒乓流水线重叠、无损 MXFP8 Ring-4 AllReduce (`M>=16`)、SP4 `cuBLASLt` 零停顿预热、槽位无关 `ctx_b=0..3` CUDA Graph 预热、0-ULP 球界剪枝 CSA2 索引器、无偏 `KL=0` 批量推测解码（EMC + 4 分支 Tree-DSpark + 纯 Rust Blumer 后缀自动机），并同时支持紧凑型 **2× GB10 TP2 EXL3 零落盘集群** 与纯 Rust **`naizi bake-lora`** 正交去审查 LoRA 烘焙。
- **零页缓存 `O_DIRECT + io_uring` Engram 与三级分片 KV 池**：`189 GiB` FP8 Engram 直读 NVMe 零污染 OS 页缓存（`0 B` Swap），搭配 3-bit 内存无损缩放表（`2.14 GiB`）、抗扫描 `S3-FIFO` 缓存、L0 GPU FP4 / L2 CX-7 RDMA / L3 NVMe 三级 CoW KV 池，以及分块边界短请求抢占调度。
- **完整生产级 API 与 12 路故障看门狗**：原生兼容 OpenAI（`/v1/chat/completions`、`/v1/completions`、`/v1/responses`、`/v1/models`）与 Anthropic（`/v1/messages`、`/v1/messages/count_tokens`），内置 Prometheus `/metrics`、完整 UTF-8 JSON Schema 语法状态机、在线字节流零落盘 LoRA 热切（带多节点原子回滚）、DSML 工具调用解析器与 12 路 First-Fault CAS `FatalWatchdog`。

---

## 3. 官方原版权重

```bash
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /data/models/DeepSeek-V4.1-Flash-1214
```

> 详细架构与全部真机分项评测数据请参阅英文主文档 [README.md](README.md) 及底层架构说明 [ARCHITECTURE.md](ARCHITECTURE.md)。

---

## 4. 快速部署（`4× GB10 · 2200 MHz 锁频 · 零环境变量`）

```bash
# 1. 编译、运行全部单测与 0-Spill SASS 门禁审计
RUSTFLAGS="-D warnings" cargo test --workspace
RUSTFLAGS="-D warnings" cargo build --release
bash scripts/audit_sass.sh target/release/naizi

# 2. 硬件调优（UMA 水位、NVMe APST、X925 Engram 调频、GPU 锁定 2200 MHz；直连网口可加 `--mtu 9000`）
sudo ./scripts/hw_tune.sh --mtu 9000
./target/release/naizi probe

# 3. 启动 3 台 Worker 节点（Rank 1 / 2 / 3）
./target/release/naizi worker \
  --rank <1|2|3> --world-size 4 --parallel tp4 \
  --master <RANK0_MGMT_IP> \
  --model-dir /data/models/DeepSeek-V4.1-Flash-1214 \
  --max-slots 32 --max-chunk 32768 --max-comp-len 1048576 --gids auto

# 4. 启动 Master 节点（Rank 0，OpenAI + Anthropic 双协议监听 :8100）
./target/release/naizi serve \
  --parallel tp4 --bind-ip <RANK0_MGMT_IP> \
  --model-dir /data/models/DeepSeek-V4.1-Flash-1214 \
  --max-slots 32 --max-chunk 32768 --max-comp-len 1048576 --gids auto \
  --host 0.0.0.0 --port 8100
```

> 在全部节点追加 `--strict` 可启用纯 BF16 注意力（`Q×K^T` 与 `P×V`）、纯 BF16 Ring-4 集合通信与全词表 BF16 LM-Head 严格参考模式。如需同时挂载运行时无审查 LoRA 模型，只需在 Rank 0 追加 `--lora-dir /path/to/lora-adapter`（Rank 0 自动将字节流广播给所有 Worker，Worker 无需本地 LoRA 文件）；紧凑型 `2× GB10` TP2 EXL3 零落盘部署与 `naizi bake-lora` 用法请参阅 [README.md](README.md)。

---

## 5. 贡献者与开源协议

感谢全部 **17 位** 参与共建 **NaiZi** 的维护者与贡献者（完整名录见 [CONTRIBUTORS.md](CONTRIBUTORS.md)）。
本项目采用 **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** 协议开源。
