//! Self-Contained Pure-Rust Baseline & Progressive DCT JPEG Decoder (ISO/IEC 10918-1 SOF0/SOF1/SOF2).
//!
//! Eliminates external `python3` PIL subprocesses completely with zero additional crates.
//! Supports 8-bit Baseline (SOF0), Extended Sequential (SOF1), and Progressive (SOF2) JPEG
//! (grayscale & 3-component YCbCr with 4:4:4, 4:2:2, 4:2:0 subsampling, multi-scan spectral
//! selection & successive approximation, custom Huffman & quantization tables, and DRI restarts).

use anyhow::{bail, Result};

const MAX_JPEG_PIXELS: usize = 64 * 1024 * 1024; // 64 MP safety ceiling

const ZIGZAG_UNZIG: [usize; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

#[derive(Clone, Default)]
struct HuffTable {
    max_code: [i32; 17],
    val_offset: [i32; 17],
    values: Vec<u8>,
    valid: bool,
}

impl HuffTable {
    fn build(counts: &[u8; 16], values: Vec<u8>) -> Result<Self> {
        let mut max_code = [-1i32; 17];
        let mut val_offset = [0i32; 17];
        let mut code: i32 = 0;
        let mut idx: i32 = 0;
        for len in 1..=16usize {
            let cnt = counts[len - 1] as i32;
            if cnt > 0 {
                val_offset[len] = idx - code;
                for _ in 0..cnt {
                    if (idx as usize) >= values.len() {
                        bail!("Malformed JPEG DHT table length");
                    }
                    code += 1;
                    idx += 1;
                }
                max_code[len] = code - 1;
            }
            code <<= 1;
        }
        Ok(Self {
            max_code,
            val_offset,
            values,
            valid: true,
        })
    }
}

#[derive(Clone, Copy, Default)]
struct Component {
    id: u8,
    h_samp: usize,
    v_samp: usize,
    qt_id: usize,
    dc_id: usize,
    ac_id: usize,
    dc_pred: i32,
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u32,
    bits: u8,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self { data, pos, buf: 0, bits: 0 }
    }

    fn reset_bits(&mut self) {
        self.buf = 0;
        self.bits = 0;
    }

    fn next_byte(&mut self) -> Result<u8> {
        while self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            if b == 0xFF {
                if self.pos >= self.data.len() {
                    return Ok(0);
                }
                let next = self.data[self.pos];
                if next == 0x00 {
                    self.pos += 1;
                    return Ok(0xFF);
                }
                if (0xD0..=0xD7).contains(&next) {
                    // Restart marker inside entropy stream
                    self.pos += 1;
                    continue;
                }
                // Reached EOI or another marker; pad zeros
                self.pos -= 1;
                return Ok(0);
            }
            return Ok(b);
        }
        Ok(0)
    }

    #[inline]
    fn read_bit(&mut self) -> Result<u32> {
        if self.bits == 0 {
            let b = self.next_byte()?;
            self.buf = b as u32;
            self.bits = 8;
        }
        self.bits -= 1;
        Ok((self.buf >> self.bits) & 1)
    }

    fn read_bits(&mut self, n: u8) -> Result<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()?;
        }
        Ok(v)
    }

    fn decode_huff(&mut self, tbl: &HuffTable) -> Result<u8> {
        if !tbl.valid {
            bail!("Missing JPEG Huffman table");
        }
        let mut code: i32 = 0;
        for len in 1..=16usize {
            code = (code << 1) | (self.read_bit()? as i32);
            if tbl.max_code[len] >= 0 && code <= tbl.max_code[len] {
                let idx = (code + tbl.val_offset[len]) as usize;
                return tbl
                    .values
                    .get(idx)
                    .copied()
                    .ok_or_else(|| anyhow::anyhow!("JPEG Huffman index out of range"));
            }
        }
        bail!("Invalid JPEG Huffman code sequence")
    }

    fn receive_extend(&mut self, n: u8) -> Result<i32> {
        if n == 0 {
            return Ok(0);
        }
        if n > 15 {
            bail!("Invalid JPEG magnitude category {}", n);
        }
        let v = self.read_bits(n)? as i32;
        let threshold = 1 << (n - 1);
        if v < threshold {
            Ok(v - ((1 << n) - 1))
        } else {
            Ok(v)
        }
    }

    /// Advance past any remaining entropy bytes in the current scan until the next `0xFF` marker
    /// (excluding stuffed `0xFF 0x00` and restart markers `0xFF 0xD0..=0xD7`).
    fn finish_scan(&mut self) -> usize {
        while self.pos < self.data.len() {
            if self.data[self.pos] == 0xFF {
                if self.pos + 1 >= self.data.len() {
                    return self.data.len();
                }
                let next = self.data[self.pos + 1];
                if next == 0x00 || (0xD0..=0xD7).contains(&next) {
                    self.pos += 2;
                    continue;
                }
                if next == 0xFF {
                    self.pos += 1;
                    continue;
                }
                return self.pos;
            }
            self.pos += 1;
        }
        self.pos
    }
}

/// Decode one Progressive AC-first block (Ah == 0, Ss > 0) into zigzag coefficients.
fn decode_prog_ac_first(
    br: &mut BitReader<'_>,
    ac_tbl: &HuffTable,
    coef: &mut [i32; 64],
    ss: usize,
    se: usize,
    al: u8,
    eobrun: &mut usize,
) -> Result<()> {
    if *eobrun > 0 {
        *eobrun -= 1;
        return Ok(());
    }
    let mut k = ss;
    while k <= se {
        let rs = br.decode_huff(ac_tbl)?;
        let r = (rs >> 4) as usize;
        let s = rs & 0x0F;
        if s == 0 {
            if r == 15 {
                k += 16;
            } else {
                let extra = if r > 0 { br.read_bits(r as u8)? as usize } else { 0 };
                *eobrun = (1usize << r) + extra - 1;
                break;
            }
        } else {
            if s > 10 {
                bail!("Invalid JPEG 8-bit AC magnitude category {}", s);
            }
            k += r;
            if k > se || k >= 64 {
                break;
            }
            let val = br.receive_extend(s)?;
            coef[k] = val.saturating_mul(1i32 << al);
            k += 1;
        }
    }
    Ok(())
}

/// Refine a single already-nonzero coefficient bit during Progressive AC-refine scan (Ah > 0).
#[inline]
fn refine_nonzero(br: &mut BitReader<'_>, c: &mut i32, al: u8) -> Result<()> {
    let bit = br.read_bit()?;
    if bit != 0 {
        let delta = 1i32 << al;
        if *c > 0 {
            *c = c.saturating_add(delta);
        } else {
            *c = c.saturating_sub(delta);
        }
    }
    Ok(())
}

/// Decode one Progressive AC-refine block (Ah > 0, Ss > 0) into zigzag coefficients.
fn decode_prog_ac_refine(
    br: &mut BitReader<'_>,
    ac_tbl: &HuffTable,
    coef: &mut [i32; 64],
    ss: usize,
    se: usize,
    al: u8,
    eobrun: &mut usize,
) -> Result<()> {
    let mut k = ss;
    let p1 = 1i32 << al;
    let m1 = -p1;
    if *eobrun == 0 {
        while k <= se {
            let rs = br.decode_huff(ac_tbl)?;
            let mut r = (rs >> 4) as usize;
            let s = rs & 0x0F;
            let mut new_val = 0i32;
            if s != 0 {
                let sign = br.read_bit()?;
                new_val = if sign != 0 { p1 } else { m1 };
            } else if r != 15 {
                let extra = if r > 0 { br.read_bits(r as u8)? as usize } else { 0 };
                *eobrun = (1usize << r) + extra;
                break;
            }
            while k <= se {
                if coef[k] != 0 {
                    refine_nonzero(br, &mut coef[k], al)?;
                } else {
                    if r == 0 {
                        break;
                    }
                    r -= 1;
                }
                k += 1;
            }
            if s != 0 && k <= se {
                coef[k] = new_val;
            }
            k += 1;
        }
    }
    if *eobrun > 0 {
        while k <= se {
            if coef[k] != 0 {
                refine_nonzero(br, &mut coef[k], al)?;
            }
            k += 1;
        }
        *eobrun -= 1;
    }
    Ok(())
}

/// Reconstruct RGB8 image from per-component un-dequantized zigzag coefficient grids.
fn reconstruct_rgb8(
    width: usize,
    height: usize,
    comps: &[Component],
    q_tables: &[[u16; 64]; 4],
    coef_grids: &[Vec<[i32; 64]>],
    mcus_x: usize,
    mcus_y: usize,
) -> Vec<u8> {
    let max_h = comps.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = comps.iter().map(|c| c.v_samp).max().unwrap_or(1);
    let mut planes: Vec<(usize, usize, Vec<u8>)> = Vec::with_capacity(comps.len());
    for (ci, c) in comps.iter().enumerate() {
        let blocks_x = mcus_x * c.h_samp;
        let blocks_y = mcus_y * c.v_samp;
        let pw = blocks_x * 8;
        let ph = blocks_y * 8;
        let mut plane = vec![128u8; pw * ph];
        let qt = &q_tables[c.qt_id];
        let grid = &coef_grids[ci];
        for by in 0..blocks_y {
            for bx in 0..blocks_x {
                let zz = &grid[by * blocks_x + bx];
                let mut deq = [0i32; 64];
                for k in 0..64 {
                    deq[ZIGZAG_UNZIG[k]] = zz[k].saturating_mul(qt[k] as i32);
                }
                let pixels = idct_8x8(&deq);
                for py in 0..8 {
                    let dst_row = (by * 8 + py) * pw + bx * 8;
                    plane[dst_row..dst_row + 8].copy_from_slice(&pixels[py * 8..py * 8 + 8]);
                }
            }
        }
        planes.push((pw, ph, plane));
    }

    let mut rgb = vec![0u8; width * height * 3];
    if comps.len() == 1 {
        let (pw, _, ref p0) = planes[0];
        for y in 0..height {
            for x in 0..width {
                let g = p0[y * pw + x];
                let d = (y * width + x) * 3;
                rgb[d] = g;
                rgb[d + 1] = g;
                rgb[d + 2] = g;
            }
        }
    } else {
        let (pw0, _, ref p0) = planes[0];
        let (pw1, _, ref p1) = planes[1];
        let (pw2, _, ref p2) = planes[2];
        let c0 = comps[0];
        let c1 = comps[1];
        let c2 = comps[2];
        for y in 0..height {
            let y0 = y * c0.v_samp / max_v;
            let y1 = y * c1.v_samp / max_v;
            let y2 = y * c2.v_samp / max_v;
            for x in 0..width {
                let x0 = x * c0.h_samp / max_h;
                let x1 = x * c1.h_samp / max_h;
                let x2 = x * c2.h_samp / max_h;
                let yy = p0[y0 * pw0 + x0] as f32;
                let cb = (p1[y1 * pw1 + x1] as f32) - 128.0;
                let cr = (p2[y2 * pw2 + x2] as f32) - 128.0;
                let r = (yy + 1.402 * cr).round().clamp(0.0, 255.0) as u8;
                let g = (yy - 0.344136 * cb - 0.714136 * cr).round().clamp(0.0, 255.0) as u8;
                let b = (yy + 1.772 * cb).round().clamp(0.0, 255.0) as u8;
                let d = (y * width + x) * 3;
                rgb[d] = r;
                rgb[d + 1] = g;
                rgb[d + 2] = b;
            }
        }
    }
    rgb
}

/// Exact 2D 8x8 Inverse Discrete Cosine Transform (separable 1D rows + cols).
/// Uses a process-cached cosine lookup table (`OnceLock`) instead of recomputing 64 `cos()` per block.
fn idct_8x8(block: &[i32; 64]) -> [u8; 64] {
    static COS_TBL: std::sync::OnceLock<[[f32; 8]; 8]> = std::sync::OnceLock::new();
    let cos_tbl = COS_TBL.get_or_init(|| {
        let mut t = [[0.0f32; 8]; 8];
        for x in 0..8 {
            for u in 0..8 {
                t[x][u] = (((2 * x + 1) * u) as f32 * std::f32::consts::PI / 16.0).cos();
            }
        }
        t
    });
    let mut tmp = [0.0f32; 64];
    for r in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0f32;
            for u in 0..8 {
                let cu = if u == 0 { std::f32::consts::FRAC_1_SQRT_2 } else { 1.0 };
                sum += cu * (block[r * 8 + u] as f32) * cos_tbl[x][u];
            }
            tmp[r * 8 + x] = sum * 0.5;
        }
    }
    let mut out = [0u8; 64];
    for c in 0..8 {
        for y in 0..8 {
            let mut sum = 0.0f32;
            for v in 0..8 {
                let cv = if v == 0 { std::f32::consts::FRAC_1_SQRT_2 } else { 1.0 };
                sum += cv * tmp[v * 8 + c] * cos_tbl[y][v];
            }
            let val = (sum * 0.5 + 128.0).round().clamp(0.0, 255.0) as u8;
            out[y * 8 + c] = val;
        }
    }
    out
}

/// Decode a Baseline (SOF0), Extended Sequential (SOF1), or Progressive (SOF2) JPEG into RGB8 bytes.
pub fn decode_jpeg_rgb8(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>)> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        bail!("Not a valid JPEG stream (missing SOI)");
    }

    let mut q_tables = [[0u16; 64]; 4];
    let mut q_valid = [false; 4];
    let mut dc_tables: [HuffTable; 4] = Default::default();
    let mut ac_tables: [HuffTable; 4] = Default::default();
    let mut width = 0usize;
    let mut height = 0usize;
    let mut comps: Vec<Component> = Vec::new();
    let mut restart_interval: usize = 0;
    let mut is_progressive = false;
    let mut max_h = 1usize;
    let mut max_v = 1usize;
    let mut mcus_x = 0usize;
    let mut mcus_y = 0usize;
    let mut coef_grids: Vec<Vec<[i32; 64]>> = Vec::new();
    let mut decoded_any_scan = false;
    let mut sos_count = 0usize;
    const MAX_JPEG_SOS_SCANS: usize = 32;

    let mut pos = 2usize;
    while pos + 1 < bytes.len() {
        if bytes[pos] != 0xFF {
            pos += 1;
            continue;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;
        if marker == 0xD9 {
            break; // EOI
        }
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        if pos + 2 > bytes.len() {
            bail!("Truncated JPEG marker 0x{:02X}", marker);
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            bail!("Invalid JPEG segment length {} for marker 0x{:02X}", seg_len, marker);
        }
        let seg = &bytes[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0xDB => {
                // DQT
                let mut i = 0usize;
                while i < seg.len() {
                    let info = seg[i];
                    i += 1;
                    let prec = info >> 4;
                    let tid = (info & 0x0F) as usize;
                    if tid >= 4 {
                        bail!("Invalid JPEG quantization table id {}", tid);
                    }
                    if prec == 0 {
                        if i + 64 > seg.len() { bail!("Truncated 8-bit DQT"); }
                        for k in 0..64 {
                            q_tables[tid][k] = seg[i + k] as u16;
                        }
                        i += 64;
                    } else if prec == 1 {
                        if i + 128 > seg.len() { bail!("Truncated 16-bit DQT"); }
                        for k in 0..64 {
                            q_tables[tid][k] = u16::from_be_bytes([seg[i + 2 * k], seg[i + 2 * k + 1]]);
                        }
                        i += 128;
                    } else {
                        bail!("Unsupported JPEG DQT precision {}", prec);
                    }
                    q_valid[tid] = true;
                }
            }
            0xC4 => {
                // DHT
                let mut i = 0usize;
                while i < seg.len() {
                    let info = seg[i];
                    i += 1;
                    let class = info >> 4; // 0=DC, 1=AC
                    let tid = (info & 0x0F) as usize;
                    if tid >= 4 || i + 16 > seg.len() {
                        bail!("Invalid JPEG DHT header");
                    }
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[i..i + 16]);
                    i += 16;
                    let total: usize = counts.iter().map(|&c| c as usize).sum();
                    if i + total > seg.len() {
                        bail!("Truncated JPEG DHT symbols");
                    }
                    let vals = seg[i..i + total].to_vec();
                    i += total;
                    let tbl = HuffTable::build(&counts, vals)?;
                    if class == 0 {
                        dc_tables[tid] = tbl;
                    } else {
                        ac_tables[tid] = tbl;
                    }
                }
            }
            0xDD => {
                // DRI
                if seg.len() >= 2 {
                    restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
                }
            }
            0xC0 | 0xC1 | 0xC2 => {
                // SOF0 (Baseline), SOF1 (Extended Sequential), SOF2 (Progressive DCT)
                if !comps.is_empty() {
                    bail!("Duplicate JPEG SOF marker");
                }
                is_progressive = marker == 0xC2;
                if seg.len() < 6 { bail!("Truncated JPEG SOF"); }
                let prec = seg[0];
                if prec != 8 { bail!("Unsupported JPEG bit depth {}", prec); }
                height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                let ncomp = seg[5] as usize;
                if width == 0 || height == 0 || width.saturating_mul(height) > MAX_JPEG_PIXELS {
                    bail!("JPEG dimensions out of bounds: {}x{}", width, height);
                }
                if (ncomp != 1 && ncomp != 3) || seg.len() < 6 + ncomp * 3 {
                    bail!("Unsupported JPEG component count {}", ncomp);
                }
                comps.clear();
                for c in 0..ncomp {
                    let base = 6 + c * 3;
                    let id = seg[base];
                    let samp = seg[base + 1];
                    let qt_id = seg[base + 2] as usize;
                    let h_samp = (samp >> 4) as usize;
                    let v_samp = (samp & 0x0F) as usize;
                    if h_samp == 0 || v_samp == 0 || h_samp > 4 || v_samp > 4 || qt_id >= 4 {
                        bail!("Invalid JPEG component sampling factors");
                    }
                    comps.push(Component {
                        id,
                        h_samp,
                        v_samp,
                        qt_id,
                        dc_id: 0,
                        ac_id: 0,
                        dc_pred: 0,
                    });
                }
                max_h = comps.iter().map(|c| c.h_samp).max().unwrap_or(1);
                max_v = comps.iter().map(|c| c.v_samp).max().unwrap_or(1);
                mcus_x = (width + max_h * 8 - 1) / (max_h * 8);
                mcus_y = (height + max_v * 8 - 1) / (max_v * 8);
                let total_blocks: usize = comps
                    .iter()
                    .try_fold(0usize, |acc, c| {
                        mcus_x
                            .checked_mul(c.h_samp)
                            .and_then(|x| x.checked_mul(mcus_y))
                            .and_then(|x| x.checked_mul(c.v_samp))
                            .and_then(|x| acc.checked_add(x))
                    })
                    .ok_or_else(|| anyhow::anyhow!("JPEG MCU block count overflow"))?;
                // Cap coefficient grid at 1,048,576 blocks (~256 MiB) to prevent crafted progressive JPEG OOM.
                if total_blocks > 1_048_576 {
                    bail!("JPEG coefficient grid too large ({} blocks)", total_blocks);
                }
                coef_grids = comps
                    .iter()
                    .map(|c| vec![[0i32; 64]; mcus_x * c.h_samp * mcus_y * c.v_samp])
                    .collect();
            }
            0xDA => {
                // SOS — Start of Scan (supports Baseline/Extended & Progressive multi-scan)
                if comps.is_empty() || width == 0 || height == 0 {
                    bail!("JPEG SOS appeared before SOF");
                }
                sos_count += 1;
                if sos_count > MAX_JPEG_SOS_SCANS {
                    bail!("JPEG exceeds maximum scan count ({})", MAX_JPEG_SOS_SCANS);
                }
                if seg.is_empty() { bail!("Truncated JPEG SOS"); }
                let ns = seg[0] as usize;
                if ns == 0 || ns > comps.len() || seg.len() < 1 + ns * 2 + 3 {
                    bail!("Invalid JPEG SOS scan component count (ns={})", ns);
                }
                let mut scan_order = Vec::with_capacity(ns);
                for s in 0..ns {
                    let cid = seg[1 + s * 2];
                    let td_ta = seg[2 + s * 2];
                    let Some(c_idx) = comps.iter().position(|c| c.id == cid) else {
                        bail!("Unknown JPEG component id {} in SOS", cid);
                    };
                    let dc_id = (td_ta >> 4) as usize;
                    let ac_id = (td_ta & 0x0F) as usize;
                    if dc_id >= 4 || ac_id >= 4 || !q_valid[comps[c_idx].qt_id] {
                        bail!("Invalid JPEG Huffman/DQT table reference in SOS");
                    }
                    comps[c_idx].dc_id = dc_id;
                    comps[c_idx].ac_id = ac_id;
                    scan_order.push(c_idx);
                }
                let ss = seg[1 + ns * 2] as usize;
                let se = seg[2 + ns * 2] as usize;
                let ahal = seg[3 + ns * 2];
                let ah = ahal >> 4;
                let al = ahal & 0x0F;
                if ss > se || se >= 64 {
                    bail!("Invalid JPEG spectral selection Ss={} Se={}", ss, se);
                }
                if al > 13 || ah > 13 {
                    bail!("Invalid JPEG successive approximation Ah={} Al={}", ah, al);
                }
                for c in &mut comps {
                    c.dc_pred = 0;
                }
                let mut br = BitReader::new(bytes, pos);
                let mut eobrun = 0usize;
                let mut mcu_idx = 0usize;

                if !is_progressive {
                    if ns == 1 {
                        let ci = scan_order[0];
                        let stride_x = mcus_x * comps[ci].h_samp;
                        let comp_bx = ((width * comps[ci].h_samp + max_h - 1) / max_h + 7) / 8;
                        let comp_by = ((height * comps[ci].v_samp + max_v - 1) / max_v + 7) / 8;
                        let dc_id = comps[ci].dc_id;
                        let ac_id = comps[ci].ac_id;
                        for by in 0..comp_by {
                            for bx in 0..comp_bx {
                                if restart_interval > 0 && mcu_idx > 0 && (mcu_idx % restart_interval) == 0 {
                                    br.reset_bits();
                                    comps[ci].dc_pred = 0;
                                }
                                let coef = &mut coef_grids[ci][by * stride_x + bx];
                                let t = br.decode_huff(&dc_tables[dc_id])?;
                                comps[ci].dc_pred += br.receive_extend(t)?;
                                coef[0] = comps[ci].dc_pred;
                                let mut k = 1usize;
                                while k < 64 {
                                    let rs = br.decode_huff(&ac_tables[ac_id])?;
                                    if rs == 0x00 { break; }
                                    if rs == 0xF0 { k += 16; continue; }
                                    k += (rs >> 4) as usize;
                                    if k >= 64 { break; }
                                    let s_cat = rs & 0x0F;
                                    if s_cat > 10 {
                                        bail!("Invalid JPEG 8-bit AC magnitude category {}", s_cat);
                                    }
                                    coef[k] = br.receive_extend(s_cat)?;
                                    k += 1;
                                }
                                mcu_idx += 1;
                            }
                        }
                    } else {
                        for my in 0..mcus_y {
                            for mx in 0..mcus_x {
                                if restart_interval > 0 && mcu_idx > 0 && (mcu_idx % restart_interval) == 0 {
                                    br.reset_bits();
                                    for c in &mut comps { c.dc_pred = 0; }
                                }
                                for &ci in &scan_order {
                                    let h_s = comps[ci].h_samp;
                                    let v_s = comps[ci].v_samp;
                                    let bx_tot = mcus_x * h_s;
                                    let dc_id = comps[ci].dc_id;
                                    let ac_id = comps[ci].ac_id;
                                    for vy in 0..v_s {
                                        for hx in 0..h_s {
                                            let coef = &mut coef_grids[ci][(my * v_s + vy) * bx_tot + (mx * h_s + hx)];
                                            let t = br.decode_huff(&dc_tables[dc_id])?;
                                            comps[ci].dc_pred += br.receive_extend(t)?;
                                            coef[0] = comps[ci].dc_pred;
                                            let mut k = 1usize;
                                            while k < 64 {
                                                let rs = br.decode_huff(&ac_tables[ac_id])?;
                                                if rs == 0x00 { break; }
                                                if rs == 0xF0 { k += 16; continue; }
                                                k += (rs >> 4) as usize;
                                                if k >= 64 { break; }
                                                let s_cat = rs & 0x0F;
                                                if s_cat > 10 {
                                                    bail!("Invalid JPEG 8-bit AC magnitude category {}", s_cat);
                                                }
                                                coef[k] = br.receive_extend(s_cat)?;
                                                k += 1;
                                            }
                                        }
                                    }
                                }
                                mcu_idx += 1;
                            }
                        }
                    }
                } else if ss == 0 {
                    // Progressive DC scan (interleaved or single component)
                    if ns == 1 {
                        let ci = scan_order[0];
                        let stride_x = mcus_x * comps[ci].h_samp;
                        let comp_bx = ((width * comps[ci].h_samp + max_h - 1) / max_h + 7) / 8;
                        let comp_by = ((height * comps[ci].v_samp + max_v - 1) / max_v + 7) / 8;
                        let dc_id = comps[ci].dc_id;
                        for by in 0..comp_by {
                            for bx in 0..comp_bx {
                                if restart_interval > 0 && mcu_idx > 0 && (mcu_idx % restart_interval) == 0 {
                                    br.reset_bits();
                                    comps[ci].dc_pred = 0;
                                }
                                let coef = &mut coef_grids[ci][by * stride_x + bx];
                                if ah == 0 {
                                    let t = br.decode_huff(&dc_tables[dc_id])?;
                                    comps[ci].dc_pred += br.receive_extend(t)?;
                                    coef[0] = comps[ci].dc_pred << al;
                                } else if br.read_bit()? != 0 {
                                    coef[0] |= 1i32 << al;
                                }
                                mcu_idx += 1;
                            }
                        }
                    } else {
                        for my in 0..mcus_y {
                            for mx in 0..mcus_x {
                                if restart_interval > 0 && mcu_idx > 0 && (mcu_idx % restart_interval) == 0 {
                                    br.reset_bits();
                                    for c in &mut comps { c.dc_pred = 0; }
                                }
                                for &ci in &scan_order {
                                    let h_s = comps[ci].h_samp;
                                    let v_s = comps[ci].v_samp;
                                    let bx_tot = mcus_x * h_s;
                                    let dc_id = comps[ci].dc_id;
                                    for vy in 0..v_s {
                                        for hx in 0..h_s {
                                            let coef = &mut coef_grids[ci][(my * v_s + vy) * bx_tot + (mx * h_s + hx)];
                                            if ah == 0 {
                                                let t = br.decode_huff(&dc_tables[dc_id])?;
                                                comps[ci].dc_pred += br.receive_extend(t)?;
                                                coef[0] = comps[ci].dc_pred << al;
                                            } else if br.read_bit()? != 0 {
                                                coef[0] |= 1i32 << al;
                                            }
                                        }
                                    }
                                }
                                mcu_idx += 1;
                            }
                        }
                    }
                } else {
                    // Progressive AC scan (always single component per ISO/IEC 10918-1)
                    let ci = scan_order[0];
                    let stride_x = mcus_x * comps[ci].h_samp;
                    let comp_bx = ((width * comps[ci].h_samp + max_h - 1) / max_h + 7) / 8;
                    let comp_by = ((height * comps[ci].v_samp + max_v - 1) / max_v + 7) / 8;
                    let ac_id = comps[ci].ac_id;
                    for by in 0..comp_by {
                        for bx in 0..comp_bx {
                            if restart_interval > 0 && mcu_idx > 0 && (mcu_idx % restart_interval) == 0 {
                                br.reset_bits();
                                eobrun = 0;
                            }
                            let coef = &mut coef_grids[ci][by * stride_x + bx];
                            if ah == 0 {
                                decode_prog_ac_first(&mut br, &ac_tables[ac_id], coef, ss, se, al, &mut eobrun)?;
                            } else {
                                decode_prog_ac_refine(&mut br, &ac_tables[ac_id], coef, ss, se, al, &mut eobrun)?;
                            }
                            mcu_idx += 1;
                        }
                    }
                }
                decoded_any_scan = true;
                pos = br.finish_scan();
            }
            _ => {}
        }
    }

    if !decoded_any_scan {
        bail!("JPEG stream ended before SOS scan");
    }
    let rgb = reconstruct_rgb8(width, height, &comps, &q_tables, &coef_grids, mcus_x, mcus_y);
    Ok((width, height, rgb))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal valid 8x8 solid-gray Baseline JPEG (1 component, DC=0, all AC=0 -> mid-gray 128).
    fn minimal_8x8_gray_jpeg() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&[0xFF, 0xD8]); // SOI
        // DQT table 0: all 1s
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        out.extend_from_slice(&[1u8; 64]);
        // SOF0: 8-bit, 8x8, 1 comp id=1, 1x1, qt=0
        out.extend_from_slice(&[0xFF, 0xC0, 0x00, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
        // DHT DC table 0: 1 symbol of len 1 (code 0 -> symbol 0)
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, 0x00]);
        out.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00]);
        // DHT AC table 0: 1 symbol of len 1 (code 0 -> EOB 0x00)
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, 0x10]);
        out.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00]);
        // SOS: 1 comp id=1, dc=0, ac=0, Ss=0, Se=63, Ah/Al=0
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 63, 0]);
        // Scan data: DC=0 (bit 0) + AC=EOB (bit 0) -> byte 0x00
        out.push(0x00);
        out.extend_from_slice(&[0xFF, 0xD9]); // EOI
        out
    }

    #[test]
    fn pure_rust_jpeg_decodes_valid_8x8_baseline_image() {
        let jpg = minimal_8x8_gray_jpeg();
        let (w, h, rgb) = decode_jpeg_rgb8(&jpg).unwrap();
        assert_eq!((w, h), (8, 8));
        assert_eq!(rgb.len(), 8 * 8 * 3);
        assert!(rgb.iter().all(|&v| v == 128));
    }

    #[test]
    fn jpeg_rejects_corrupt_header() {
        assert!(decode_jpeg_rgb8(&[0, 1, 2, 3, 4]).is_err());
    }

    #[test]
    fn pure_rust_jpeg_decodes_multi_scan_sof2_progressive_image() {
        let mut out = Vec::new();
        out.extend_from_slice(&[0xFF, 0xD8]); // SOI
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]); // DQT 0: all 1s
        out.extend_from_slice(&[1u8; 64]);
        // SOF2 Progressive: 8-bit, 8x8, 1 comp id=1, 1x1, qt=0
        out.extend_from_slice(&[0xFF, 0xC2, 0x00, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
        // DHT DC 0: 1 symbol len 1 -> 0x00
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, 0x00]);
        out.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00]);
        // DHT AC 0: 1 symbol len 1 -> 0x00 (EOB)
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, 0x10]);
        out.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00]);
        // Scan 1: DC first (Ss=0, Se=0, Ah=0, Al=1) -> DC=0
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 0, 0x01, 0x00]);
        // Scan 2: DC refine (Ss=0, Se=0, Ah=1, Al=0) -> bit=0
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 0, 0x10, 0x00]);
        // Scan 3: AC first (Ss=1, Se=63, Ah=0, Al=0) -> EOB
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 1, 63, 0x00, 0x00]);
        out.extend_from_slice(&[0xFF, 0xD9]); // EOI

        let (w, h, rgb) = decode_jpeg_rgb8(&out).unwrap();
        assert_eq!((w, h), (8, 8));
        assert!(rgb.iter().all(|&v| v == 128));
    }

    #[test]
    fn jpeg_rejects_oversized_dimensions_without_oom() {
        // Craft SOF0 with 65535 x 65535 (> 64 MP cap) -> must bail cleanly without allocating
        let mut out = Vec::new();
        out.extend_from_slice(&[0xFF, 0xD8]);
        out.extend_from_slice(&[0xFF, 0xC0, 0x00, 11, 8, 0xFF, 0xFF, 0xFF, 0xFF, 1, 1, 0x11, 0]);
        out.extend_from_slice(&[0xFF, 0xD9]);
        assert!(decode_jpeg_rgb8(&out).is_err());
    }

    #[test]
    fn jpeg_decodes_3_component_ycbcr_444_baseline_block() {
        let mut out = Vec::new();
        out.extend_from_slice(&[0xFF, 0xD8]);
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        out.extend_from_slice(&[1u8; 64]);
        // SOF0: 8x8, 3 components (Y, Cb, Cr) 1x1 each, qt=0
        out.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 17, 8, 0, 8, 0, 8, 3,
            1, 0x11, 0,
            2, 0x11, 0,
            3, 0x11, 0,
        ]);
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, 0x00]);
        out.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00]);
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, 0x10]);
        out.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00]);
        // SOS: 3 components, all dc=0 ac=0, Ss=0 Se=63 Ah/Al=0
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0]);
        out.push(0x00); // 6 zero bits: (DC=0, AC=EOB) x 3
        out.extend_from_slice(&[0xFF, 0xD9]);
        let (w, h, rgb) = decode_jpeg_rgb8(&out).unwrap();
        assert_eq!((w, h), (8, 8));
        assert!(rgb.iter().all(|&v| v == 128));
    }

    #[test]
    fn jpeg_rejects_invalid_ac_category_and_excessive_al_without_overflow() {
        // Craft Baseline JPEG with AC Huffman symbol 0x0B (category s=11 > ITU-T T.81 8-bit max 10)
        let mut out = Vec::new();
        out.extend_from_slice(&[0xFF, 0xD8]);
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        out.extend_from_slice(&[1u8; 64]);
        out.extend_from_slice(&[0xFF, 0xC0, 0x00, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, 0x00]);
        out.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00]);
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, 0x10]);
        out.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x0B]);
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 63, 0]);
        out.extend_from_slice(&[0x00, 0x00, 0x00]);
        out.extend_from_slice(&[0xFF, 0xD9]);
        assert!(decode_jpeg_rgb8(&out).is_err());

        // Craft Progressive SOS with Al=15 (> 13) -> must bail cleanly
        let mut bad_al = Vec::new();
        bad_al.extend_from_slice(&[0xFF, 0xD8]);
        bad_al.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        bad_al.extend_from_slice(&[1u8; 64]);
        bad_al.extend_from_slice(&[0xFF, 0xC2, 0x00, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
        bad_al.extend_from_slice(&[0xFF, 0xC4, 0x00, 20, 0x00]);
        bad_al.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x00]);
        bad_al.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 0, 0x0F]);
        bad_al.extend_from_slice(&[0x00, 0xFF, 0xD9]);
        assert!(decode_jpeg_rgb8(&bad_al).is_err());
    }
}
