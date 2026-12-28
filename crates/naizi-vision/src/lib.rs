//! NaiZi Pure-Rust Multimodal Image Preprocessor (Exact DeepSeek-V4.1-Flash-1214 Vision Spec)
//!
//! - Pure-Rust in-process decoding for PNG, WebP, GIF, BMP, and Baseline/Extended/Progressive JPEG
//! - SSRF-hardened remote image fetcher (blocks private/loopback/metadata IPs & redirects)
//! - Overflow-checked dimension & BMP bounds validation (<= 64 MP ceiling)
//! - Exact `ImageOps.pad` centered on neutral gray `(127, 127, 127)` & BF16 patch packing

pub mod cache;
pub mod jpeg;
pub mod ssrf;

pub use cache::{prepared_image_digest128, VisionEmbedCache};

use anyhow::{bail, Context, Result};
use base64::Engine as _;
use naizi_core::{f32_to_bf16_bits, VisionConfig};
use std::io::Cursor;

const MAX_IMAGE_PIXELS: usize = 64 * 1024 * 1024; // 64 MP safety ceiling

#[derive(Debug, Clone)]
pub struct PreparedImage {
    pub patches_bf16: Vec<u16>, // [n_vit_h * n_vit_w * 3 * p * p]
    pub n_vit_h: usize,
    pub n_vit_w: usize,
    pub n_llm_h: usize,
    pub n_llm_w: usize,
}

impl PreparedImage {
    #[inline]
    pub fn total_llm_tokens(&self) -> usize {
        num_image_tokens(self.n_llm_h, self.n_llm_w)
    }
}

#[derive(Debug, Clone)]
pub enum ImageSource {
    DataUrl(String),
    Base64(String),
    HttpUrl(String),
}

#[inline]
pub fn num_image_tokens(n_llm_h: usize, n_llm_w: usize) -> usize {
    n_llm_h * (n_llm_w + 1) + 2
}

#[inline]
fn llm_grid(best_height: usize, best_width: usize, patch_size: usize, downsample_ratio: usize) -> (usize, usize) {
    let vh = best_height / patch_size;
    let vw = best_width / patch_size;
    ((vh + downsample_ratio - 1) / downsample_ratio, (vw + downsample_ratio - 1) / downsample_ratio)
}

fn solve_resize_ratio(
    height: usize,
    width: usize,
    patch_size: usize,
    downsample_ratio: usize,
    max_n_token: usize,
) -> (usize, usize) {
    let r = (height as f64) / (width.max(1) as f64);
    let max_w_float = (((max_n_token as f64) - 2.0) / r + 0.25).sqrt() - 0.5;
    let max_h_float = max_w_float * r;
    let cell = patch_size * downsample_ratio;
    if max_w_float < 1.0 {
        return (((max_n_token.saturating_sub(2)) / 2).max(1) * cell, cell);
    }
    if max_h_float < 1.0 {
        return (cell, (max_n_token.saturating_sub(3)).max(1) * cell);
    }
    let beta = (max_w_float.floor() * (cell as f64) / (width as f64))
        .min(max_h_float.floor() * (cell as f64) / (height as f64));
    let bh = (((height as f64) * beta / (patch_size as f64)).floor() as usize).max(1) * patch_size;
    let bw = (((width as f64) * beta / (patch_size as f64)).floor() as usize).max(1) * patch_size;
    (bh, bw)
}

pub fn plan_image_grid(orig_w: usize, orig_h: usize, vc: &VisionConfig) -> (usize, usize, usize, usize) {
    let p = vc.patch_size;
    let ds = vc.downsample_ratio;
    let max_tok = vc.max_image_tokens;
    let mut w = orig_w.max(1);
    let mut h = orig_h.max(1);
    if let Some(max_r) = vc.max_wh_ratio {
        if (w as f64) > (h as f64) * max_r {
            w = (((h as f64) * max_r) as usize).max(1);
        }
    }
    let px = w.saturating_mul(h);
    if px > 0 && px < vc.min_pixels {
        let ratio = ((vc.min_pixels as f64) / (px as f64)).sqrt();
        w = ((w as f64) * ratio) as usize;
        h = ((h as f64) * ratio) as usize;
    }
    let mut best_w = ((w + p - 1) / p) * p;
    let mut best_h = ((h + p - 1) / p) * p;
    let (mut n_llm_h, mut n_llm_w) = llm_grid(best_h, best_w, p, ds);
    if num_image_tokens(n_llm_h, n_llm_w) > max_tok {
        let (nh, nw) = solve_resize_ratio(h, w, p, ds, max_tok);
        best_h = nh;
        best_w = nw;
        let g = llm_grid(best_h, best_w, p, ds);
        n_llm_h = g.0;
        n_llm_w = g.1;
    }
    (n_llm_h, n_llm_w, best_h, best_w)
}

pub fn fetch_image_bytes(src: &ImageSource) -> Result<Vec<u8>> {
    match src {
        ImageSource::Base64(b64) => {
            if b64.len() > ssrf::MAX_IMAGE_BYTES * 2 {
                bail!("Base64 image payload exceeds size limit");
            }
            let clean: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
            base64::engine::general_purpose::STANDARD
                .decode(&clean)
                .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(&clean))
                .context("Failed decoding base64 image payload")
        }
        ImageSource::DataUrl(url) => {
            if url.len() > ssrf::MAX_IMAGE_BYTES * 2 {
                bail!("Data URL image payload exceeds size limit");
            }
            let (hdr, payload) = url
                .split_once(',')
                .ok_or_else(|| anyhow::anyhow!("Invalid data: URL (missing comma)"))?;
            if !hdr.contains(";base64") {
                bail!("Unsupported data URL encoding: {}", hdr);
            }
            let clean: String = payload.chars().filter(|c| !c.is_whitespace()).collect();
            base64::engine::general_purpose::STANDARD
                .decode(&clean)
                .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(&clean))
                .context("Failed decoding data:image base64 payload")
        }
        ImageSource::HttpUrl(url) => ssrf::fetch_safe_http_image(url),
    }
}

fn check_dimensions(w: usize, h: usize) -> Result<()> {
    if w == 0 || h == 0 {
        bail!("Image dimensions cannot be zero ({}x{})", w, h);
    }
    let Some(px) = w.checked_mul(h) else {
        bail!("Image dimensions overflow ({}x{})", w, h);
    };
    if px > MAX_IMAGE_PIXELS {
        bail!("Image exceeds 64 MP ceiling ({}x{} = {} px)", w, h, px);
    }
    Ok(())
}

/// Pure-Rust image decoder supporting PNG, WebP, GIF, uncompressed 24/32-bit BMP, and JPEG (SOF0/SOF1/SOF2).
pub fn decode_rgb8(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>)> {
    if bytes.len() < 8 {
        bail!("Image payload too small ({} bytes)", bytes.len());
    }
    // 1. PNG
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        let mut decoder = png::Decoder::new(Cursor::new(bytes));
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder.read_info().context("PNG header decode failed")?;
        let info_hdr = reader.info();
        check_dimensions(info_hdr.width as usize, info_hdr.height as usize)?;
        let out_sz = reader.output_buffer_size().unwrap_or(0);
        if out_sz == 0 || out_sz > MAX_IMAGE_PIXELS * 4 {
            bail!("PNG output buffer size out of bounds: {}", out_sz);
        }
        let mut buf = vec![0u8; out_sz];
        let info = reader.next_frame(&mut buf).context("PNG frame decode failed")?;
        let raw = &buf[..info.buffer_size()];
        let w = info.width as usize;
        let h = info.height as usize;
        let alpha_over_white = |c: u8, a: u8| -> u8 {
            if a == 255 {
                c
            } else if a == 0 {
                255
            } else {
                let cv = c as u16;
                let av = a as u16;
                ((cv * av + 255u16 * (255u16 - av) + 127u16) / 255u16) as u8
            }
        };
        let rgb = match info.color_type {
            png::ColorType::Rgb => raw.to_vec(),
            png::ColorType::Rgba => {
                let mut out = Vec::with_capacity(w * h * 3);
                for px in raw.chunks_exact(4) {
                    let a = px[3];
                    out.push(alpha_over_white(px[0], a));
                    out.push(alpha_over_white(px[1], a));
                    out.push(alpha_over_white(px[2], a));
                }
                out
            }
            png::ColorType::Grayscale => {
                let mut out = Vec::with_capacity(w * h * 3);
                for &g in raw {
                    out.extend_from_slice(&[g, g, g]);
                }
                out
            }
            png::ColorType::GrayscaleAlpha => {
                let mut out = Vec::with_capacity(w * h * 3);
                for px in raw.chunks_exact(2) {
                    let v = alpha_over_white(px[0], px[1]);
                    out.extend_from_slice(&[v, v, v]);
                }
                out
            }
            other => bail!("Unsupported PNG color type after EXPAND: {:?}", other),
        };
        return Ok((w, h, rgb));
    }

    // 2. WebP (static only; reject animated & duplicate primary chunks + bound decoder memory)
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        // Pre-validate RIFF chunk framing to reject duplicate VP8X/VP8/VP8L DoS payloads early.
        let riff_len = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        let end = riff_len.saturating_add(8).min(bytes.len());
        let mut off = 12usize;
        let mut seen_vp8x = false;
        let mut seen_image_chunk = false;
        while off + 8 <= end {
            let tag = &bytes[off..off + 4];
            let clen = u32::from_le_bytes([bytes[off + 4], bytes[off + 5], bytes[off + 6], bytes[off + 7]]) as usize;
            let padded = clen.checked_add(clen & 1).ok_or_else(|| anyhow::anyhow!("WebP chunk length overflow"))?;
            let next = off.checked_add(8).and_then(|v| v.checked_add(padded)).ok_or_else(|| anyhow::anyhow!("WebP chunk offset overflow"))?;
            if next > bytes.len() {
                bail!("Truncated WebP RIFF chunk");
            }
            if tag == b"VP8X" {
                if seen_vp8x {
                    bail!("Duplicate WebP VP8X chunk");
                }
                seen_vp8x = true;
            } else if tag == b"VP8 " || tag == b"VP8L" {
                if seen_image_chunk {
                    bail!("Duplicate WebP image bitstream chunk");
                }
                seen_image_chunk = true;
            }
            off = next;
        }
        let mut dec = image_webp::WebPDecoder::new(Cursor::new(bytes)).context("WebP header decode failed")?;
        dec.set_memory_limit(MAX_IMAGE_PIXELS.saturating_mul(4));
        if dec.is_animated() {
            bail!("Animated WebP images are not supported");
        }
        let (w_u32, h_u32) = dec.dimensions();
        let (w, h) = (w_u32 as usize, h_u32 as usize);
        check_dimensions(w, h)?;
        let has_alpha = dec.has_alpha();
        let bpp = if has_alpha { 4 } else { 3 };
        let mut raw = vec![0u8; w * h * bpp];
        dec.read_image(&mut raw).context("WebP pixel decode failed")?;
        let rgb = if has_alpha {
            let mut out = Vec::with_capacity(w * h * 3);
            for px in raw.chunks_exact(4) {
                out.extend_from_slice(&px[0..3]);
            }
            out
        } else {
            raw
        };
        return Ok((w, h, rgb));
    }

    // 3. GIF (first frame)
    if bytes.starts_with(b"GIF8") {
        let mut opts = gif::DecodeOptions::new();
        opts.set_color_output(gif::ColorOutput::RGBA);
        let mut dec = opts.read_info(Cursor::new(bytes)).context("GIF decode failed")?;
        let w = dec.width() as usize;
        let h = dec.height() as usize;
        check_dimensions(w, h)?;
        if let Some(frame) = dec.read_next_frame().context("GIF frame failed")? {
            let mut out = vec![0u8; w * h * 3];
            let fw = frame.width as usize;
            let fh = frame.height as usize;
            let fx = frame.left as usize;
            let fy = frame.top as usize;
            for r in 0..fh {
                if fy + r >= h { break; }
                for c in 0..fw {
                    if fx + c >= w { break; }
                    let s = (r * fw + c) * 4;
                    let d = ((fy + r) * w + (fx + c)) * 3;
                    out[d] = frame.buffer[s];
                    out[d + 1] = frame.buffer[s + 1];
                    out[d + 2] = frame.buffer[s + 2];
                }
            }
            return Ok((w, h, out));
        }
        bail!("GIF contains no frames");
    }

    // 4. Uncompressed 24/32-bit BMP (checked arithmetic — immune to crafted header overflow!)
    if bytes.len() >= 54 && &bytes[0..2] == b"BM" {
        let data_off = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
        let w = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
        let h_raw = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
        let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
        let comp = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);
        if w > 0 && h_raw != 0 && comp == 0 && (bpp == 24 || bpp == 32) {
            let uw = w as usize;
            let uh = h_raw.unsigned_abs() as usize;
            check_dimensions(uw, uh)?;
            let top_down = h_raw < 0;
            let row_stride = uw
                .checked_mul(bpp as usize)
                .and_then(|bits| bits.checked_add(31))
                .map(|b| (b / 32) * 4)
                .ok_or_else(|| anyhow::anyhow!("BMP row stride overflow"))?;
            let total_img = row_stride
                .checked_mul(uh)
                .and_then(|s| data_off.checked_add(s))
                .ok_or_else(|| anyhow::anyhow!("BMP buffer size overflow"))?;
            if total_img > bytes.len() {
                bail!("Truncated BMP payload ({} needed, {} available)", total_img, bytes.len());
            }
            let mut out = vec![0u8; uw * uh * 3];
            let step = (bpp / 8) as usize;
            for y in 0..uh {
                let src_y = if top_down { y } else { uh - 1 - y };
                let row = &bytes[data_off + src_y * row_stride..data_off + (src_y + 1) * row_stride];
                for x in 0..uw {
                    let d = (y * uw + x) * 3;
                    out[d] = row[x * step + 2];
                    out[d + 1] = row[x * step + 1];
                    out[d + 2] = row[x * step];
                }
            }
            return Ok((uw, uh, out));
        }
        bail!("Unsupported BMP encoding (w={}, h={}, bpp={}, comp={})", w, h_raw, bpp, comp);
    }

    // 5. JPEG (Baseline SOF0, Extended SOF1, Progressive SOF2)
    if bytes.starts_with(&[0xFF, 0xD8]) {
        return jpeg::decode_jpeg_rgb8(bytes);
    }

    bail!("Unsupported image format (supported: PNG, WebP, GIF, 24/32-bit BMP, JPEG)")
}

fn resize_rgb8(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let mut dst = vec![0u8; dw * dh * 3];
    let scale_x = (sw as f32) / (dw as f32);
    let scale_y = (sh as f32) / (dh as f32);
    let box_x = scale_x > 1.5;
    let box_y = scale_y > 1.5;
    for y in 0..dh {
        for x in 0..dw {
            if box_x || box_y {
                let x0 = (((x as f32) * scale_x).floor() as usize).min(sw - 1);
                let x1 = ((((x + 1) as f32) * scale_x).ceil() as usize).min(sw).max(x0 + 1);
                let y0 = (((y as f32) * scale_y).floor() as usize).min(sh - 1);
                let y1 = ((((y + 1) as f32) * scale_y).ceil() as usize).min(sh).max(y0 + 1);
                let mut acc = [0u32; 3];
                let mut cnt = 0u32;
                for sy in y0..y1 {
                    for sx in x0..x1 {
                        let off = (sy * sw + sx) * 3;
                        acc[0] += src[off] as u32;
                        acc[1] += src[off + 1] as u32;
                        acc[2] += src[off + 2] as u32;
                        cnt += 1;
                    }
                }
                let d = (y * dw + x) * 3;
                dst[d] = ((acc[0] + cnt / 2) / cnt) as u8;
                dst[d + 1] = ((acc[1] + cnt / 2) / cnt) as u8;
                dst[d + 2] = ((acc[2] + cnt / 2) / cnt) as u8;
            } else {
                let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (sw - 1) as f32);
                let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f32);
                let x0 = fx.floor() as usize;
                let y0 = fy.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let y1 = (y0 + 1).min(sh - 1);
                let wx = fx - (x0 as f32);
                let wy = fy - (y0 as f32);
                let w00 = (1.0 - wx) * (1.0 - wy);
                let w10 = wx * (1.0 - wy);
                let w01 = (1.0 - wx) * wy;
                let w11 = wx * wy;
                let p00 = (y0 * sw + x0) * 3;
                let p10 = (y0 * sw + x1) * 3;
                let p01 = (y1 * sw + x0) * 3;
                let p11 = (y1 * sw + x1) * 3;
                let d = (y * dw + x) * 3;
                for c in 0..3 {
                    let v = w00 * (src[p00 + c] as f32)
                        + w10 * (src[p10 + c] as f32)
                        + w01 * (src[p01 + c] as f32)
                        + w11 * (src[p11 + c] as f32);
                    dst[d + c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    dst
}

fn pad_resize_rgb8(src: &[u8], sw: usize, sh: usize, bw: usize, bh: usize, direct_stretch: bool) -> Vec<u8> {
    if direct_stretch {
        return resize_rgb8(src, sw, sh, bw, bh);
    }
    let scale = ((bw as f64) / (sw as f64)).min((bh as f64) / (sh as f64));
    let rw = (((sw as f64) * scale).round() as usize).clamp(1, bw);
    let rh = (((sh as f64) * scale).round() as usize).clamp(1, bh);
    let resized = resize_rgb8(src, sw, sh, rw, rh);
    if rw == bw && rh == bh {
        return resized;
    }
    let mut canvas = vec![127u8; bw * bh * 3];
    let ox = (bw - rw) / 2;
    let oy = (bh - rh) / 2;
    for y in 0..rh {
        let src_row = &resized[y * rw * 3..(y + 1) * rw * 3];
        let dst_off = ((oy + y) * bw + ox) * 3;
        canvas[dst_off..dst_off + rw * 3].copy_from_slice(src_row);
    }
    canvas
}

pub fn prepare_image(src: &ImageSource, vc: &VisionConfig) -> Result<PreparedImage> {
    let raw = fetch_image_bytes(src)?;
    let (sw, sh, rgb) = decode_rgb8(&raw)?;
    let p = vc.patch_size;
    let (n_llm_h, n_llm_w, best_h, best_w) = plan_image_grid(sw, sh, vc);
    let n_vit_h = best_h / p;
    let n_vit_w = best_w / p;
    let stretch = vc
        .max_wh_ratio
        .map(|mr| (sw as f64) >= mr * (sh as f64))
        .unwrap_or(false);
    let padded = pad_resize_rgb8(&rgb, sw, sh, best_w, best_h, stretch);

    let mut lut = [0u16; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let f = ((i as f32) / 255.0 - 0.5) / 0.5;
        *slot = f32_to_bf16_bits(f);
    }
    let patch_elems = 3 * p * p;
    let mut patches_bf16 = vec![0u16; n_vit_h * n_vit_w * patch_elems];
    for vh in 0..n_vit_h {
        for vw in 0..n_vit_w {
            let p_base = (vh * n_vit_w + vw) * patch_elems;
            for c in 0..3 {
                let c_base = p_base + c * p * p;
                for py in 0..p {
                    let img_y = vh * p + py;
                    let row_off = (img_y * best_w + vw * p) * 3 + c;
                    let dst_off = c_base + py * p;
                    for px in 0..p {
                        patches_bf16[dst_off + px] = lut[padded[row_off + px * 3] as usize];
                    }
                }
            }
        }
    }

    Ok(PreparedImage {
        patches_bf16,
        n_vit_h,
        n_vit_w,
        n_llm_h,
        n_llm_w,
    })
}

pub fn assemble_image_span_bf16(
    aligner_bf16: &[u16],
    n_llm_h: usize,
    n_llm_w: usize,
    hidden: usize,
    image_start: &[u16],
    image_newline: &[u16],
    image_end: &[u16],
) -> Vec<u16> {
    let total_toks = num_image_tokens(n_llm_h, n_llm_w);
    let mut out = Vec::with_capacity(total_toks * hidden);
    out.extend_from_slice(image_start);
    for r in 0..n_llm_h {
        let row_start = r * n_llm_w * hidden;
        let row_end = (r + 1) * n_llm_w * hidden;
        out.extend_from_slice(&aligner_bf16[row_start..row_end]);
        out.extend_from_slice(image_newline);
    }
    out.extend_from_slice(image_end);
    debug_assert_eq!(out.len(), total_toks * hidden);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_vc() -> VisionConfig {
        VisionConfig {
            num_hidden_layers: 32,
            hidden_size: 1152,
            num_attention_heads: 16,
            intermediate_size: 4304,
            patch_size: 14,
            rope_theta: 10000.0,
            downsample_ratio: 3,
            max_image_tokens: 1024,
            min_pixels: 295936,
            max_wh_ratio: None,
        }
    }

    #[test]
    fn plan_image_grid_respects_max_tokens_and_token_count() {
        let vc = sample_vc();
        let (lh, lw, bh, bw) = plan_image_grid(256, 256, &vc);
        assert!(bh % vc.patch_size == 0 && bw % vc.patch_size == 0);
        assert!(num_image_tokens(lh, lw) <= vc.max_image_tokens);
        // 256x256 scales up to ~546x546 -> 39x39 ViT -> 13x13 LLM -> 13*(13+1)+2 = 184 tokens
        assert!(num_image_tokens(lh, lw) >= 100);

        let (lh2, lw2, _, _) = plan_image_grid(4096, 4096, &vc);
        assert!(num_image_tokens(lh2, lw2) <= vc.max_image_tokens);
    }

    #[test]
    fn crafted_bmp_overflow_is_rejected_without_panic() {
        let mut bad_bmp = vec![0u8; 64];
        bad_bmp[0] = b'B';
        bad_bmp[1] = b'M';
        bad_bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bad_bmp[18..22].copy_from_slice(&i32::MAX.to_le_bytes());
        bad_bmp[22..26].copy_from_slice(&i32::MAX.to_le_bytes());
        bad_bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        assert!(decode_rgb8(&bad_bmp).is_err());
    }

    #[test]
    fn valid_2x2_bmp_decodes_and_prepares_bf16_patches() {
        // 2x2 24-bit bottom-up BMP (row stride = 8 bytes, BGR order)
        let mut bmp = vec![0u8; 54 + 16];
        bmp[0] = b'B';
        bmp[1] = b'M';
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&2i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&2i32.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        // Red pixels (B=0, G=0, R=255)
        for row in 0..2 {
            let base = 54 + row * 8;
            bmp[base + 2] = 255;
            bmp[base + 5] = 255;
        }
        let (w, h, rgb) = decode_rgb8(&bmp).unwrap();
        assert_eq!((w, h), (2, 2));
        assert_eq!(&rgb[0..3], &[255, 0, 0]);

        let b64 = base64::engine::general_purpose::STANDARD.encode(&bmp);
        let prep = prepare_image(&ImageSource::Base64(b64), &sample_vc()).unwrap();
        assert_eq!(prep.patches_bf16.len(), prep.n_vit_h * prep.n_vit_w * 3 * 14 * 14);
        assert_eq!(prep.total_llm_tokens(), num_image_tokens(prep.n_llm_h, prep.n_llm_w));
    }

    #[test]
    fn png_trns_colour_key_for_grayscale_and_rgb_composites_onto_white() {
        // 1. Grayscale 2x1 PNG with tRNS colour-key = 0 (pixel 0 transparent -> white, pixel 1 opaque 42)
        let mut g_buf = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut g_buf, 2, 1);
            enc.set_color(png::ColorType::Grayscale);
            enc.set_depth(png::BitDepth::Eight);
            enc.set_trns(vec![0u8, 0u8]);
            let mut w = enc.write_header().unwrap();
            w.write_image_data(&[0u8, 42u8]).unwrap();
        }
        let (gw, gh, grgb) = decode_rgb8(&g_buf).unwrap();
        assert_eq!((gw, gh), (2, 1));
        assert_eq!(&grgb[0..3], &[255, 255, 255]);
        assert_eq!(&grgb[3..6], &[42, 42, 42]);

        // 2. RGB 2x1 PNG with tRNS colour-key = (10, 20, 30) (pixel 0 transparent -> white, pixel 1 opaque)
        let mut r_buf = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut r_buf, 2, 1);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            enc.set_trns(vec![0u8, 10u8, 0u8, 20u8, 0u8, 30u8]);
            let mut w = enc.write_header().unwrap();
            w.write_image_data(&[10u8, 20u8, 30u8, 100u8, 150u8, 200u8]).unwrap();
        }
        let (rw, rh, rrgb) = decode_rgb8(&r_buf).unwrap();
        assert_eq!((rw, rh), (2, 1));
        assert_eq!(&rrgb[0..3], &[255, 255, 255]);
        assert_eq!(&rrgb[3..6], &[100, 150, 200]);
    }
}
