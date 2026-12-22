# NaiZi-G · Visual Redesign & Dynamic Load Visualizer Proposal

> 本目录仅为**独立视觉设计提案与交互原型**，未改动任何底层 Rust/CUDA 推理引擎代码。  
> 配色基准对齐 `assets/naizi_g_v1_benchmarks.png`（深海暗蓝 `#0D1117` · 赛博青 `#06B6D4` · 翠绿 `#10B981` · 极光紫 `#A855F7`）。

## 预览入口

- **总览页面**：`index.html`（对比旧版与新版 Logo、Mascot 及动态负载原型）
- **并发破防 Live2D 动态负载监控舱（趣味版）**：`naizi_anime_live2d.html`
  - **单发 = 1 只外人黑金大手，双发及以上 = 双手齐上**（随并发 `C=1 → C=32` 实时联动）
  - **7 帧同源原生 CG 微表情**：单发嘲讽（含 Wink / 虎牙切换）→ 双发破功惊羞 → 深潮红忍耐喘息（含眨眼瑟缩）→ 满载失神吐舌过载
  - **默认穿衣安全模式（Safe by Default）**：所有可选图层均做成独立开关按钮，默认关闭
- **硬核工程遥测版动态核心原型**：`naizi_load_viz.html` + `naizi_core_pulse.svg`
  - 对接 `naizi-serve` `/metrics` + `/state` 指标名（16 Slot 环、KV 池、双轨 RoCEv2、12 路 Watchdog）

## 动态预览

| 露脸看板娘（C=1 单手嘲讽 → C=32 双手过载） | 黄金胸口特写（POV 外人双手交替揉捏） |
| :---: | :---: |
| ![Progression](naizi_mascot_smug_to_ahegao_groping.gif) | ![Dual Hands](naizi_closeup_dual_hands_groping.gif) |

## 正式矢量 Logo & 吉祥物提案

- `naizi_logo_orbit.svg` / `naizi_logo_orbit_wordmark.svg`（方案 A：Orbit Core 双环 RoCEv2 轨道 × N/G 核）
- `naizi_logo_monolith.svg`（方案 B：Monolith Prism 极简几何棱镜）
- `naizi_mascot_navigator.png` / `naizi_mascot_operator.png`（硬核专业风 Mascot）
