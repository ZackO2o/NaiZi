//! NaiZi Adaptive Slack-Guided Prefill Slice Controller.
//!
//! Eliminates multi-second decode ITL freezes when long prompts (16K-1M) arrive concurrently
//! with active streaming decoders (`NAIZI_ADAPTIVE_SLICE`, `NAIZI_INTERLEAVE_ITL_MS`).
//! Zero latency penalty when no long prefill is active; zero throughput penalty on pure cold prefill.

/// Live EMA-driven Adaptive SP4 Prefill Slice Controller.
///
/// When decoders are concurrently active, dynamically sizes each prefill slice to fit inside the
/// target ITL budget (`NAIZI_INTERLEAVE_ITL_MS`, default `165 ms`) while preserving `128`-aligned
/// SP4 fast-path efficiency (`1024 / 2048 / 4096 / 8192`).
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
            .unwrap_or(165.0)
            .clamp(55.0, 2000.0);
        Self {
            enabled,
            target_itl_ms,
            prefill_ms_per_1k_ema: 68.0, // ~14.7K tok/s initial prior on 4x GB10 SP4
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
        let ms_per_1k = (elapsed_ms * 1000.0 / (chunk_tokens as f32)).clamp(20.0, 500.0);
        self.prefill_ms_per_1k_ema = 0.75 * self.prefill_ms_per_1k_ema + 0.25 * ms_per_1k;
    }

    pub fn observe_decode(&mut self, elapsed_ms: f32) {
        if elapsed_ms > 0.5 && elapsed_ms < 500.0 && elapsed_ms.is_finite() {
            self.decode_step_ms_ema = 0.80 * self.decode_step_ms_ema + 0.20 * elapsed_ms;
        }
    }

    /// Select the largest `128`-aligned SP4 prefill slice that fits within the active decode ITL budget.
    /// - `avg_accept_tokens` is the mean tokens emitted per decode step (`1 + accept_ema`), giving larger
    ///   safe slice slack when decoders produce multi-token speculative bursts.
    /// - `n_prefilling` scales up cleanly to `8192`-tok throughput slices when `>= 2` long prompts are
    ///   queued concurrently (avoiding staggered multi-prefill head-of-line inflation while keeping ITL bounded).
    pub fn select_interleave_chunk(
        &self,
        max_cap: usize,
        avg_accept_tokens: f32,
        n_prefilling: usize,
        is_tp4: bool,
    ) -> usize {
        if !self.enabled || !is_tp4 {
            return max_cap;
        }
        if n_prefilling >= 2 {
            return 8192usize.min(max_cap).max(1024.min(max_cap));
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

    /// Number of decode steps to execute between interleaved prefill slices to keep client reserves healthy.
    pub fn decode_steps_per_slice(&self, avg_accept_tokens: f32, n_prefilling: usize, is_tp4: bool) -> usize {
        if !self.enabled || !is_tp4 {
            return if is_tp4 { 1 } else { 3 };
        }
        if n_prefilling >= 2 || avg_accept_tokens >= 3.0 {
            1
        } else {
            2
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

        // Multi-prefill backlog (>= 2 active prefills) steps up to 8192-tok slices + 1 decode step
        assert_eq!(ctrl.select_interleave_chunk(24576, 1.5, 3, true), 8192);
        assert_eq!(ctrl.decode_steps_per_slice(1.5, 3, true), 1);

        // Slow prefill observation shrinks single-intruder slice to protect decode ITL
        ctrl.observe_prefill(4096, 800.0);
        ctrl.observe_prefill(4096, 800.0);
        let c_slow = ctrl.select_interleave_chunk(24576, 1.5, 1, true);
        assert!(c_slow <= c_prose);
    }
}
