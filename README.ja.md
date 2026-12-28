<p align="center">
  <img src="assets/naizi_logo.png" alt="NaiZi Logo" width="180" />
</p>

<h1 align="center">NaiZi v1.5.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp; <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <strong>日本語</strong>
</p>

<p align="center">
  <strong>100% ネイティブ無損失・純 Rust + Blackwell <code>sm_121a</code> 分散推論エンジン — NVIDIA DGX Spark (GB10) + ConnectX-7 RoCEv2 クラスタ専用設計</strong>
</p>

<p align="center">
  <a href="https://github.com/ZackO2o/NaiZi/actions/workflows/ci.yml"><img src="https://github.com/ZackO2o/NaiZi/actions/workflows/ci.yml/badge.svg" alt="CI Quality Gate" /></a>
  <img src="https://img.shields.io/badge/release-v1.5.0-22d3ee?style=flat-square" alt="Release v1.5.0" />
  <img src="https://img.shields.io/badge/Quality-12%2F12_FULL_PASS-10b981?style=flat-square" alt="Quality 12/12 Full Pass" />
  <img src="https://img.shields.io/badge/Structured_Decode-288.7_tok%2Fs-10b981?style=flat-square" alt="288.7 tok/s Structured Decode" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-a855f7?style=flat-square" alt="MITNC-1.0 License" />
  <img src="https://img.shields.io/badge/Precision-100%25_Native_Zero--Loss-10b981?style=flat-square" alt="100% Native Zero-Loss" />
  <img src="https://img.shields.io/badge/GPU_Clock-2200_MHz_Locked-06b6d4?style=flat-square" alt="2200 MHz Locked" />
  <img src="https://img.shields.io/badge/Cold_Prefill_128K-16%2C100_tok%2Fs-06b6d4?style=flat-square" alt="16,100 tok/s Cold Prefill" />
  <img src="https://img.shields.io/badge/Swarm_C16-660.0_tok%2Fs-f59e0b?style=flat-square" alt="660.0 tok/s C16 Swarm" />
  <img src="https://img.shields.io/badge/362K_Short_TTFT-340.7_ms-10b981?style=flat-square" alt="340.7 ms Short TTFT" />
  <img src="https://img.shields.io/badge/SASS_Audit-0--Spill_Verified-f59e0b?style=flat-square" alt="0-Spill SASS Verified" />
  <img src="https://img.shields.io/badge/Zero_Python-Pure_Rust_%2B_CUDA-06b6d4?style=flat-square" alt="Pure Rust + CUDA" />
</p>

<p align="center">
  <img src="assets/naizi_v1_0_benchmarks.jpg" alt="NaiZi 実機ベンチマーク認証ボード" width="100%" />
</p>

---

## 1. 一目でわかる実機パフォーマンス（`4× NVIDIA DGX Spark GB10 · 2200 MHz 固定 · 800GbE ConnectX-7`）

> **NaiZi の強み**：多くの推論エンジンは速度のために精度を犠牲にしたり、長文処理中に他のリクエストが詰まったりします。**NaiZi** は **Python ゼロ** で Hugging Face 公式の無改変ウェイトをそのまま読み込み、**`2200 MHz`** に固定した省電力・高安定なデスクトップ 4 ノード環境でデータセンター級のスループットを実現します。

| 項目 | 実機計測値 | わかりやすい体感換算 | 計測条件・エビデンス |
| :--- | :---: | :--- | :--- |
| **単一ユーザ生成速度 (`C=1`, `v1.5.0`)** | **`288.7 tok/s`** | 構造化 JSON で人間の読書速度の **`7 倍`**、Code **`102.4`**・Prose **`71.4 tok/s`** | `v1.5.0` 無損失（`KL = 0`, `15/15`）：Structured **`288.7`** · Code **`102.4`** · Prose **`71.4`** · Staggered C4 **`15.96 s`**（gap **`1.28 s`**） |
| **コールド長文読込 (`cached=0`, `v1.5.0`)** | **`16,100 tok/s`** | **2.5 万語の書籍 1 冊をゼロから `2.14 秒`** で読了 | `v1.5.0` デフォルト純 BF16 `ldmatrix.x4`：`32K` **`15,334`**・`64K` **`15,882`**・`128K` **`16,100`**・`256K` **`16,011 tok/s`** |
| **同時多人数処理 (`C=1 → C=24`)** | **`660.0 tok/s`** | 4 台の小型機で **8–16 名が同時コーディング**（1 名あたり **`40+ tok/s`**） | `v1.5.0` `C1/C2/C4/C8` **`92.4 / 144.4 / 196.9 / 277.8`** · 貪欲 `C=8` **`404.1`** · `C=16` 最大 **`660.0`** · `C=24+RST` **`271.8`** |
| **長文キャッシュ即時再生** | **`8.66M tok/s`** | **`13.1万–26.2万` トークンを `26–30 ms`** で完全一致リプレイ | `32K` ウォーム **`22 ms`** (`1.46M tok/s`) · `128K` **`27 ms`** (`4.85M tok/s`) · `256K` **`30 ms`** (`8.66M tok/s`) |
| **高負荷時の低遅延プリエンプション** | **`340.7 ms` P50** | 他ユーザが **36 万トークン** を読込中でも短文チャットは **`0.34 秒`** で即答 | `361,879` トークン読込中の並列短文 `16/16` 全完走 · Staggered C4 最大ギャップ **`1.28 s`** |
| **ネイティブ 32 層 BF16 視覚** | **`95.4 ms` Warm** | 画像の追加質問は **`0.1 秒未満`**（**`4.8×`** 高速化）、画像間混線ゼロ | 初回 `459.4 ms` → 2 ターン目 **`95.4 ms`**（`92.7%` KV ヒット）· 衝突率 `0%` |
| **品質・機能・マルチホップ検索** | **`12/12` · `24/24`** | コーディング・ツール呼出・推論・視覚・`128K` 検索 **100% 合格** | **`12/12`** 品質ゲート（`15/15` ゲート合格）· **`24/24`** `16K–128K` 針測（`57.0 s`）· **`6/6`** 機能 |
| **無損失精度・24/7 連続稼働品質** | **全カーネル 0-Spill** | 公式ウェイト比 **精度劣化ゼロ**、メモリリーク・RDMA パケット落ちゼロ | Prompt NLL **`0.87052`**（Short **`1.29685`** / 32K **`0.55139`**, `0` non-finite）· `1,149/1,149` `0`-Spill · `0 B` Swap · `0` Xid |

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
