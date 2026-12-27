<p align="center">
  <img src="assets/naizi_logo.png" alt="NaiZi Logo" width="180" />
</p>

<h1 align="center">NaiZi v1.4.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <strong>100% ネイティブ無損失・純 Rust + Blackwell <code>sm_121a</code> 分散推論エンジン — NVIDIA DGX Spark (GB10) + ConnectX-7 RoCEv2 クラスタ専用設計</strong>
</p>

<p align="center">
  <a href="https://github.com/ZackO2o/NaiZi/actions/workflows/ci.yml"><img src="https://github.com/ZackO2o/NaiZi/actions/workflows/ci.yml/badge.svg" alt="CI Quality Gate" /></a>
  <img src="https://img.shields.io/badge/release-v1.4.0-22d3ee?style=flat-square" alt="Release v1.4.0" />
  <img src="https://img.shields.io/badge/SparkIndex_P5-85.3_Default_%7C_83.5_Strict-10b981?style=flat-square" alt="SparkIndex P5: 85.3 / 83.5" />
  <img src="https://img.shields.io/badge/Quality-12%2F12_(16.0%2F16.0)-10b981?style=flat-square" alt="Quality 12/12 (16.0/16.0)" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-a855f7?style=flat-square" alt="MITNC-1.0 License" />
  <img src="https://img.shields.io/badge/Precision-100%25_Native_Zero--Loss-10b981?style=flat-square" alt="100% Native Zero-Loss" />
  <img src="https://img.shields.io/badge/GPU_Clock-2200_MHz_Locked-06b6d4?style=flat-square" alt="2200 MHz Locked" />
  <img src="https://img.shields.io/badge/Prefill_Peak-17%2C521_Default_%7C_15%2C429_Strict-06b6d4?style=flat-square" alt="17,521 / 15,429 Cold Prefill" />
  <img src="https://img.shields.io/badge/Swarm_C16-660.0_tok%2Fs-f59e0b?style=flat-square" alt="660.0 tok/s C16 Swarm" />
  <img src="https://img.shields.io/badge/362K_Short_TTFT-340.7_ms-10b981?style=flat-square" alt="340.7 ms Short TTFT" />
  <img src="https://img.shields.io/badge/SASS_Audit-0--Spill_Verified-f59e0b?style=flat-square" alt="0-Spill SASS Verified" />
  <img src="https://img.shields.io/badge/Zero_Python-Pure_Rust_%2B_CUDA-06b6d4?style=flat-square" alt="Pure Rust + CUDA" />
</p>

<p align="center">
  <img src="assets/naizi_v1_0_benchmarks.jpg" alt="NaiZi v1.0.0 実機ベンチマーク認証ボード" width="100%" />
</p>

---

## 1. 一目でわかる実機パフォーマンス（`4× NVIDIA DGX Spark GB10 · 2200 MHz 固定 · 800GbE ConnectX-7`）

> **NaiZi の強み**：多くの推論エンジンは速度のために精度を犠牲にしたり、長文処理中に他のリクエストが詰まったりします。**NaiZi** は **Python ゼロ** で Hugging Face 公式の無改変ウェイトをそのまま読み込み、**`2200 MHz`** に固定した省電力・高安定なデスクトップ 4 ノード環境でデータセンター級のスループットを実現します。

| 項目 | 実機計測値 | わかりやすい体感換算 | 計測条件・エビデンス |
| :--- | :---: | :--- | :--- |
| **SparkModelBench Protocol 5 (`2200 MHz`)** | **`85.3` / `83.5` (`--strict`)** | **Quality `12/12`・Strict NLL `0.87075`・`Unchanged` + `Full Features`** | 標準 `v1.2.0` (`85.3`)・`--strict` **`v1.4.0`** (`2c05735`, **`83.5`**, **128K コールド `15,429 tok/s` +30.5%**, `6/6` + `8/8` 推論検証合格) |
| **コールド長文読込 (`cached=0`)** | **`17,512` / `15,429` (`--strict`)** | **2.5 万語の書籍 1 冊をゼロから `1.95–2.20 秒`** で読了 | 標準 `128K` **`17,512`**・Strict `v1.4.0`：`8K` **`11,809`**・`32K` **`14,878`**・`64K` **`15,301`**・`128K` **`15,429`**・`256K` **`15,330 tok/s`** |
| **同時多人数処理 (`C=2 → C=24`)** | **`660.0 tok/s`** | 4 台の小型機で **8–16 名が同時コーディング**（1 名あたり **`44+ tok/s`**） | Protocol 5 `C1/C2/C4/C8` **`115.3 / 153.7 / 207.7 / 307.1`** (`7.3` #1) · `C=16` 最大 **`660.0`** · `C=24+RST` **`271.8`** |
| **単一ユーザ生成速度 (`C=1`)** | **`133–142 tok/s`** | 人間の読書速度の **`3–4 倍`** で JSON・コード・思考を即時出力 | Protocol 5 `varied-v1`：Code **`102.2`** · Prose **`72.8`** · Structured **`133.1`** (`5/5`) · Staggered C4 **`14.98 s`** (`14.42 s` R3) |
| **長文キャッシュ即時再生** | **`30.47M tok/s`** | **`13.1万–65.4万` トークンを `4–120 ms`** で完全一致リプレイ | `128K` ウォーム **`4.3 ms`** (`30.47M tok/s`) · `256K` **`10.8 ms`** (`24.3M tok/s`) · `654K` **`120.4 ms`** |
| **高負荷時の低遅延プリエンプション** | **`340.7 ms` P50** | 他ユーザが **36 万トークン** を読込中でも短文チャットは **`0.34 秒`** で即答 | `361,879` トークン読込中の並列短文 `16/16` 全完走 · Staggered C4 最大ギャップ **`1.23 s`** (`TTFT 1.16..1.73 s`) |
| **ネイティブ 32 層 BF16 視覚** | **`95.4 ms` Warm** | 画像の追加質問は **`0.1 秒未満`**（**`4.8×`** 高速化）、画像間混線ゼロ | 初回 `459.4 ms` → 2 ターン目 **`95.4 ms`**（`92.7%` KV ヒット）· 衝突率 `0%` |
| **無損失精度・24/7 連続稼働品質** | **全カーネル 0-Spill** | 公式ウェイト比 **精度劣化ゼロ**、メモリリーク・RDMA パケット落ちゼロ | Prompt NLL **`0.86942`** / **`0.87075`** (`--strict`, `0` non-finite) · **`24/24`** 2-hop · `0` `LDL/STL` · `0 B` Swap · `0` CX-7 エラー |

---

## 2. クイックスタート（`4× GB10 · 2200 MHz 固定`）

```bash
# 1. 公式無改変モデルの取得
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /data/models/DeepSeek-V4.1-Flash-1214

# 2. ビルド・全テスト・0-Spill SASS 監査
RUSTFLAGS="-D warnings" cargo test --workspace
RUSTFLAGS="-D warnings" cargo build --release
bash scripts/audit_sass.sh target/release/naizi

# 3. ハードウェア最適化（UMA / NVMe APST / X925 Engram / GPU 2200 MHz ロック；直結時は `--mtu 9000`）
sudo ./scripts/hw_tune.sh --mtu 9000
./target/release/naizi probe

# 4. クラスタ起動（Worker: Rank 1,2,3 / Master: Rank 0 OpenAI & Anthropic API :8100）
./target/release/naizi worker --rank <1|2|3> --world-size 4 --parallel tp4 \
  --master <RANK0_MGMT_IP> --model-dir /data/models/DeepSeek-V4.1-Flash-1214 \
  --max-slots 32 --max-chunk 32768 --max-comp-len 1048576 --gids auto

./target/release/naizi serve --parallel tp4 --bind-ip <RANK0_MGMT_IP> \
  --model-dir /data/models/DeepSeek-V4.1-Flash-1214 \
  --max-slots 32 --max-chunk 32768 --max-comp-len 1048576 --gids auto \
  --host 0.0.0.0 --port 8100
```

> 詳細なベンチマーク表、2× GB10 TP2 EXL3 ゼロディスク構成、`naizi bake-lora` およびアーキテクチャ仕様は [README.md](README.md) と [ARCHITECTURE.md](ARCHITECTURE.md) をご覧ください。

---

## 3. コントリビュータ・ライセンス

**NaiZi** の開発に参加いただいた全 **17 名** のコントリビュータに感謝いたします（一覧：[CONTRIBUTORS.md](CONTRIBUTORS.md)）。
ライセンス：**[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**。
