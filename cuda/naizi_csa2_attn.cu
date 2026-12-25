// NaiZi CSA2 Attention & Indexer Translation Unit
// Modularized into cohesive sub-headers while preserving single-TU zero-spill register allocation.
#include "csa2/kv_commit.cuh"
#include "csa2/indexer.cuh"
#include "csa2/flash_attn.cuh"
#include "csa2/c_api.cuh"