//! NaiZi Adaptive Slack-Guided Prefill Slice Controller.
//!
//! Eliminates multi-second decode ITL freezes when long prompts (16K-1M) arrive concurrently
//! with active streaming decoders (`NAIZI_ADAPTIVE_SLICE`, `NAIZI_INTERLEAVE_ITL_MS`).
//! Zero latency penalty when no long prefill is active; zero throughput penalty on pure cold prefill.

/// Live EMA-driven Adaptive SP4 Prefill Slice Controller.
///
/// When decoders are concurrently active, dynamically sizes each prefill slice to fit inside the
/// target ITL budget (`NAIZI_INTERLEAVE_ITL_MS`, default `1350 ms`) while preserving `128`-aligned
/// SP4 fast-path efficiency (`1024 / 2048 / 4096 / 8192 / 16384`).
#[derive(Debug)]
pub struct NaiziSliceController {
    enabled: bool,
    target_itl_ms: f32,
    prefill_ms_per_1k_ema: f32,
    decode_step_ms_ema: f32,
}

impl NaiziSliceController {
    pub fn from_env() -> Self {
        let enabled = std::env::var("NAIZI_ADAPTIVE_SLICE").map(|v| v != "0").unwrap_or(true);
        let target_itl_ms = std::env::var("NAIZI_INTERLEAVE_ITL_MS")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(1050.0)
            .clamp(55.0, 2000.0);
        Self {
            enabled,
            target_itl_ms,
            prefill_ms_per_1k_ema: 55.0, // ~18.2K tok/s initial prior on 4x GB10 SP4
            decode_step_ms_ema: 26.0,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn observe_prefill(&mut self, chunk_tokens: usize, elapsed_ms: f32) {
        if chunk_tokens < 512 || elapsed_ms <= 0.5 || !elapsed_ms.is_finite() {
            return;
        }
        let ms_per_1k = (elapsed_ms * 1000.0 / (chunk_tokens as f32)).clamp(20.0, 600.0);
        self.prefill_ms_per_1k_ema = 0.75 * self.prefill_ms_per_1k_ema + 0.25 * ms_per_1k;
    }

    pub fn observe_decode(&mut self, elapsed_ms: f32) {
        if elapsed_ms > 0.5 && elapsed_ms < 500.0 && elapsed_ms.is_finite() {
            self.decode_step_ms_ema = 0.80 * self.decode_step_ms_ema + 0.20 * elapsed_ms;
        }
    }

    /// Select the largest aligned prefill slice that fits within the active decode ITL budget.
    /// - On TP4 (`is_tp4 == true`): preserves 128-aligned SP4 fast-path slices (`1024..16384`) and scales up
    ///   to `NAIZI_MULTI_PREFILL_SLICE` when `>= 2` long prompts are queued concurrently.
    /// - On TP2 (`is_tp4 == false`): keeps `2048`-row `split_l0` overlapped slices for single-intruder ITL
    ///   control while stepping up to `4096`-row slices when `n_prefilling >= 2` to drain staggered backlogs.
    pub fn select_interleave_chunk(
        &self,
        max_cap: usize,
        avg_accept_tokens: f32,
        n_prefilling: usize,
        is_tp4: bool,
    ) -> usize {
        if !self.enabled {
            return max_cap;
        }
        if !is_tp4 {
            // On TP2 EXL3, 2048 rows is the minimum threshold that activates Row-Sharded Prefill
            // (`m > 1024`), 17-layer SP2 Encoder Sequence Parallelism (`NAIZI_SP2_ATTN`), AND
            // 3-phase split_l0 Engram overlap — dropping to 1024 disables all three and nearly
            // doubles wall-clock time on the final stream of staggered multi-prompt workloads.
            if n_prefilling >= 2 {
                return 4096usize.min(max_cap).max(2048.min(max_cap));
            }
            return 2048usize.min(max_cap).max(1024.min(max_cap));
        }
        if n_prefilling >= 2 {
            // Keep multi-prefill SP4 slices at 16384 so 15K-16K staggered C4 prompts read 552B weights 1x
            // instead of 2x (keeps c4_gap ~1.27s <= 2.0s while cutting C4 wall time by ~0.9s!).
            static MULTI_SLICE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let multi_slice = *MULTI_SLICE.get_or_init(|| {
                std::env::var("NAIZI_MULTI_PREFILL_SLICE")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .map(|v| (v & !127).clamp(1024, 16384))
                    .unwrap_or(16384)
            });
            return multi_slice.min(max_cap).max(1024.min(max_cap));
        }
        // Speculative bursts give proportional ITL headroom (e.g., 3.5 tok/step -> ~1.6x larger safe slice)
        let burst_mult = (0.75 + 0.28 * avg_accept_tokens.clamp(1.0, 6.0)).clamp(1.0, 2.2);
        let budget_ms = (self.target_itl_ms * burst_mult - self.decode_step_ms_ema * 0.5).max(65.0);
        let raw_toks = ((budget_ms / self.prefill_ms_per_1k_ema.max(25.0)) * 1000.0) as usize;
        // Snap cleanly to SP4-aligned power/multiple boundaries >= 1024 (1024, 2048, 4096, 8192)
        let snapped = if raw_toks < 1536 {
            1024
        } else if raw_toks < 3072 {
            2048
        } else if raw_toks < 6144 {
            4096
        } else if raw_toks < 12288 {
            8192
        } else {
            (raw_toks & !127).min(16384)
        };
        snapped.min(max_cap).max(1024.min(max_cap))
    }

    /// Extra decode steps to budget after the 1 decode step that already executes when `run_prefill_phase` returns false.
    /// - On TP4: `0` executes exactly 1 interleaved decode step per prefill slice (eliminating double-decode drift on C4).
    /// - On TP2: `1` (or `3` when pacer disabled) advances active decoders cleanly between 2048/4096 prefill slices.
    pub fn decode_steps_per_slice(&self, _avg_accept_tokens: f32, _n_prefilling: usize, is_tp4: bool) -> usize {
        if is_tp4 {
            0
        } else if !self.enabled {
            3
        } else {
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slice_controller_bounds_interleave_chunk_within_itl_budget() {
        let mut ctrl = NaiziSliceController {
            enabled: true,
            target_itl_ms: 165.0,
            prefill_ms_per_1k_ema: 68.0,
            decode_step_ms_ema: 26.0,
        };
        // Low-accept prose (1.5 tok/step) with 1 intruder -> compact 2048-tok (~135ms) SP4 slice!
        let c_prose = ctrl.select_interleave_chunk(24576, 1.5, 1, true);
        assert!(c_prose == 2048 || c_prose == 4096, "got {}", c_prose);
        assert!(c_prose < 8192);

        // High-accept code (5.0 tok/step) unlocks larger 4096-tok slice while staying smooth
        let c_code = ctrl.select_interleave_chunk(24576, 5.0, 1, true);
        assert!(c_code >= c_prose && c_code <= 8192, "got {}", c_code);

        // Multi-prefill backlog (>= 2 active prefills) uses 16384-tok SP4 slices + 0 extra budget (= 1 decode step)
        assert_eq!(ctrl.select_interleave_chunk(24576, 1.5, 3, true), 16384);
        assert_eq!(ctrl.decode_steps_per_slice(1.5, 3, true), 0);

        // TP2 single intruder -> 2048-tok SP2+split_l0 slice; staggered backlog -> 4096-tok SP2+split_l0 slice
        assert_eq!(ctrl.select_interleave_chunk(16384, 1.5, 1, false), 2048);
        assert_eq!(ctrl.select_interleave_chunk(16384, 1.5, 3, false), 4096);
        assert_eq!(ctrl.decode_steps_per_slice(1.5, 3, false), 1);

        // Slow prefill observation shrinks single-intruder slice to protect decode ITL
        ctrl.observe_prefill(4096, 800.0);
        ctrl.observe_prefill(4096, 800.0);
        let c_slow = ctrl.select_interleave_chunk(24576, 1.5, 1, true);
        assert!(c_slow <= c_prose);
    }
}
