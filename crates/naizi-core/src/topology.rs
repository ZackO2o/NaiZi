//! Generic multi-node cluster topology (`TP=1/2/4/8` & `PP=2`) with ring neighbor routing.

use anyhow::{bail, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParallelMode {
    Tp1,
    Tp2,
    Tp4,
    Tp8,
    Pp2,
}

impl ParallelMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tp1" | "1" | "local" => Ok(Self::Tp1),
            "tp2" | "2" => Ok(Self::Tp2),
            "tp4" | "4" => Ok(Self::Tp4),
            "tp8" | "8" => Ok(Self::Tp8),
            "pp2" => Ok(Self::Pp2),
            other => bail!("Unknown --parallel mode '{}'. Expected: tp1 | tp2 | tp4 | tp8 | pp2", other),
        }
    }

    #[inline]
    pub fn world_size(self) -> usize {
        match self {
            Self::Tp1 => 1,
            Self::Tp2 | Self::Pp2 => 2,
            Self::Tp4 => 4,
            Self::Tp8 => 8,
        }
    }

    #[inline]
    pub fn is_tensor_parallel(self) -> bool {
        !matches!(self, Self::Pp2)
    }

    #[inline]
    pub fn label(self) -> &'static str {
        match self {
            Self::Tp1 => "TP1",
            Self::Tp2 => "TP2",
            Self::Tp4 => "TP4",
            Self::Tp8 => "TP8",
            Self::Pp2 => "PP2",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ClusterTopology {
    pub rank: usize,
    pub world_size: usize,
    pub mode: ParallelMode,
    pub rails: Vec<String>,
    pub gids: Vec<i32>,
}

impl ClusterTopology {
    pub fn new(
        rank: usize,
        world_size: usize,
        mode: ParallelMode,
        rails: Vec<String>,
        gids: Vec<i32>,
    ) -> Result<Self> {
        if world_size == 0 || !matches!(world_size, 1 | 2 | 4 | 8) {
            bail!("Unsupported world_size {} (supported: 1, 2, 4, 8)", world_size);
        }
        if rank >= world_size {
            bail!("rank {} out of range for world_size {}", rank, world_size);
        }
        if world_size != mode.world_size() {
            bail!("mode {:?} requires world_size={}, got {}", mode, mode.world_size(), world_size);
        }
        if world_size > 1 && rails.is_empty() {
            bail!("Multi-node topology (world_size={}) requires >= 1 RDMA rail", world_size);
        }
        Ok(Self { rank, world_size, mode, rails, gids })
    }

    #[inline]
    pub fn is_master(&self) -> bool {
        self.rank == 0
    }

    /// Next clockwise ring neighbor `(rank + 1) % world_size`.
    #[inline]
    pub fn ring_next(&self) -> usize {
        (self.rank + 1) % self.world_size
    }

    /// Previous counter-clockwise ring neighbor `(rank + world_size - 1) % world_size`.
    #[inline]
    pub fn ring_prev(&self) -> usize {
        (self.rank + self.world_size - 1) % self.world_size
    }

    /// Non-master worker ranks `1..world_size`.
    pub fn worker_ranks(&self) -> Vec<usize> {
        (1..self.world_size).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_mode_parsing_and_world_sizes() {
        assert_eq!(ParallelMode::parse("tp1").unwrap().world_size(), 1);
        assert_eq!(ParallelMode::parse("TP2").unwrap().world_size(), 2);
        assert_eq!(ParallelMode::parse("tp4").unwrap().world_size(), 4);
        assert_eq!(ParallelMode::parse("tp8").unwrap().world_size(), 8);
        assert_eq!(ParallelMode::parse("pp2").unwrap().world_size(), 2);
        assert!(!ParallelMode::Pp2.is_tensor_parallel());
        assert!(ParallelMode::parse("tp3").is_err());
    }

    #[test]
    fn ring_neighbors_and_validation_for_tp1_tp2_tp4_tp8() {
        let t1 = ClusterTopology::new(0, 1, ParallelMode::Tp1, vec![], vec![]).unwrap();
        assert_eq!(t1.ring_next(), 0);
        assert_eq!(t1.ring_prev(), 0);
        assert!(t1.worker_ranks().is_empty());

        let t4 = ClusterTopology::new(
            0, 4, ParallelMode::Tp4, vec!["rocep1s0f1".into()], vec![3]
        ).unwrap();
        assert_eq!(t4.ring_next(), 1);
        assert_eq!(t4.ring_prev(), 3);
        assert_eq!(t4.worker_ranks(), vec![1, 2, 3]);

        let t4_r3 = ClusterTopology::new(
            3, 4, ParallelMode::Tp4, vec!["rocep1s0f1".into()], vec![3]
        ).unwrap();
        assert_eq!(t4_r3.ring_next(), 0);
        assert_eq!(t4_r3.ring_prev(), 2);

        assert!(ClusterTopology::new(4, 4, ParallelMode::Tp4, vec!["r0".into()], vec![3]).is_err());
        assert!(ClusterTopology::new(0, 4, ParallelMode::Tp2, vec!["r0".into()], vec![3]).is_err());
    }
}
