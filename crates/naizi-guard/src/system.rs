//! GB10 UMA memory headroom and ACPI thermal zone readers (`< 5 us` sysfs/procfs reads).

/// Parse `/proc/meminfo` text and return effective GB10 UMA available memory in MiB.
/// On GB10 UMA kernels, `si_mem_available()` can clamp `MemAvailable` to 0 when CMA/GPU
/// reserves exceed watermarks even while `MemFree` still has >=6 GiB free.
pub fn parse_proc_meminfo_mib(txt: &str) -> Option<usize> {
    let mut mem_avail_kb: Option<usize> = None;
    let mut mem_free_kb: Option<usize> = None;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            mem_avail_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        } else if let Some(rest) = line.strip_prefix("MemFree:") {
            mem_free_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        }
        if mem_avail_kb.is_some() && mem_free_kb.is_some() {
            break;
        }
    }
    match (mem_avail_kb, mem_free_kb) {
        (Some(a), Some(f)) => Some(a.max(f) / 1024),
        (Some(a), None) => Some(a / 1024),
        (None, Some(f)) => Some(f / 1024),
        (None, None) => None,
    }
}

pub fn read_uma_mem_available_mib() -> Option<usize> {
    let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_proc_meminfo_mib(&txt)
}

pub fn read_thermal_zone_c(target_type: &str, fallback_zone: usize) -> Option<f64> {
    for z in 0..16 {
        let base = format!("/sys/class/thermal/thermal_zone{}", z);
        if let Ok(t) = std::fs::read_to_string(format!("{}/type", base)) {
            if t.trim().eq_ignore_ascii_case(target_type) {
                if let Ok(raw) = std::fs::read_to_string(format!("{}/temp", base)) {
                    if let Ok(mc) = raw.trim().parse::<f64>() {
                        return Some((mc / 100.0).round() / 10.0);
                    }
                }
            }
        }
    }
    let fb = format!("/sys/class/thermal/thermal_zone{}/temp", fallback_zone);
    let raw = std::fs::read_to_string(fb).ok()?;
    let mc: f64 = raw.trim().parse().ok()?;
    Some((mc / 100.0).round() / 10.0)
}

pub fn uma_guard_min_mib() -> usize {
    static MIN_MIB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN_MIB.get_or_init(|| {
        std::env::var("NAIZI_MIN_FREE_UMA_MIB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(3072)
    })
}

/// Returns true when `vm.min_free_kbytes` has drifted above 1 GiB (e.g. GB10 5% = 6.3 GiB
/// kernel watermark inflation, which starves `MemAvailable` down to 0 and triggers false OOMs
/// while 6+ GiB of physical UMA remains free).
#[inline]
pub fn should_clamp_min_free_kbytes(current_kb: usize, target_kb: usize) -> bool {
    current_kb > 1_048_576 && target_kb > 0 && target_kb < current_kb
}

/// Self-healing GB10 UMA guard: if `/proc/sys/vm/min_free_kbytes` exceeds 1 GiB, clamp it
/// back to `target_kb` (default `524_288` = 512 MiB) when running with root privileges.
/// Returns `Some((old_kb, new_kb))` if clamped, or `None` if already healthy / non-Linux / non-root.
pub fn clamp_gb10_min_free_kbytes(target_kb: usize) -> Option<(usize, usize)> {
    const SYSCTL_PATH: &str = "/proc/sys/vm/min_free_kbytes";
    let raw = std::fs::read_to_string(SYSCTL_PATH).ok()?;
    let cur_kb: usize = raw.trim().parse().ok()?;
    if !should_clamp_min_free_kbytes(cur_kb, target_kb) {
        return None;
    }
    std::fs::write(SYSCTL_PATH, format!("{}\n", target_kb)).ok()?;
    Some((cur_kb, target_kb))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gb10_meminfo_uses_max_of_avail_and_free() {
        let sample = "MemTotal:       129731584 kB\nMemFree:         7576576 kB\nMemAvailable:     242688 kB\n";
        assert_eq!(parse_proc_meminfo_mib(sample), Some(7399));

        let normal = "MemTotal: 129731584 kB\nMemFree: 2048000 kB\nMemAvailable: 9216000 kB\n";
        assert_eq!(parse_proc_meminfo_mib(normal), Some(9000));
        assert_eq!(parse_proc_meminfo_mib("invalid"), None);
    }

    #[test]
    fn min_free_kbytes_clamp_triggers_only_above_1gib() {
        assert!(!should_clamp_min_free_kbytes(131_072, 524_288));
        assert!(!should_clamp_min_free_kbytes(524_288, 524_288));
        assert!(!should_clamp_min_free_kbytes(1_048_576, 524_288));
        assert!(should_clamp_min_free_kbytes(6_447_232, 524_288));
        assert!(!should_clamp_min_free_kbytes(6_447_232, 0));
    }
}
