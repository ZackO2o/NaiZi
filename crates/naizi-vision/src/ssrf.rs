//! SSRF-hardened URL parser, IP blocklist, and image fetcher.
//!
//! Blocks loopback, RFC1918 private networks, RFC6598 CGNAT, link-local / cloud metadata
//! (`169.254.169.254`), unspecified, multicast, IPv6 ULA (`fc00::/7`), link-local (`fe80::/10`),
//! and IPv4-mapped private IPv6 addresses (`::ffff:127.0.0.1`). Pins the validated IP for the
//! connection to prevent DNS-rebinding and disables redirects (`--max-redirs 0`).

use anyhow::{bail, Context, Result};
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream, ToSocketAddrs};
use std::process::Command;
use std::time::Duration;

pub const MAX_IMAGE_BYTES: usize = 25 * 1024 * 1024; // 25 MiB

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHttpUrl {
    pub is_https: bool,
    pub host: String,
    pub port: u16,
    pub path_and_query: String,
}

/// Returns `true` if the IP address belongs to any internal, loopback, link-local,
/// metadata, multicast, unspecified, or reserved non-global range.
pub fn is_forbidden_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_forbidden_v4(v4),
        IpAddr::V6(v6) => is_forbidden_v6(v6),
    }
}

fn is_forbidden_v4(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    ip.is_loopback()                                // 127.0.0.0/8
        || ip.is_private()                          // 10/8, 172.16/12, 192.168/16
        || ip.is_link_local()                       // 169.254.0.0/16 (AWS/GCP/Azure metadata)
        || ip.is_broadcast()                        // 255.255.255.255
        || ip.is_documentation()                    // 192.0.2/24, 198.51.100/24, 203.0.113/24
        || ip.is_unspecified()                      // 0.0.0.0
        || ip.is_multicast()                        // 224.0.0.0/4
        || o[0] == 0                                // 0.0.0.0/8 ("this network")
        || (o[0] == 100 && (o[1] & 0xC0) == 64)     // 100.64.0.0/10 (RFC6598 CGNAT)
        || o[0] >= 240                              // 240.0.0.0/4 (reserved)
}

fn is_forbidden_v6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_forbidden_v4(v4);
    }
    let segs = ip.segments();
    // IPv4-compatible (::/96) and NAT64 well-known prefix (64:ff9b::/96)
    if segs[0] == 0 && segs[1] == 0 && segs[2] == 0 && segs[3] == 0 && segs[4] == 0 && segs[5] == 0 {
        let v4 = Ipv4Addr::new(
            (segs[6] >> 8) as u8,
            segs[6] as u8,
            (segs[7] >> 8) as u8,
            segs[7] as u8,
        );
        if !ip.is_unspecified() && !ip.is_loopback() && is_forbidden_v4(v4) {
            return true;
        }
    }
    if segs[0] == 0x0064 && segs[1] == 0xFF9B && segs[2] == 0 && segs[3] == 0 && segs[4] == 0 && segs[5] == 0 {
        let v4 = Ipv4Addr::new(
            (segs[6] >> 8) as u8,
            segs[6] as u8,
            (segs[7] >> 8) as u8,
            segs[7] as u8,
        );
        if is_forbidden_v4(v4) {
            return true;
        }
    }
    ip.is_loopback()                                // ::1
        || ip.is_unspecified()                      // ::
        || ip.is_multicast()                        // ff00::/8
        || (segs[0] & 0xFE00) == 0xFC00             // fc00::/7 (ULA private)
        || (segs[0] & 0xFFC0) == 0xFE80             // fe80::/10 (link-local)
        || (segs[0] & 0xFFC0) == 0xFEC0             // fec0::/10 (deprecated site-local)
        || segs[0] == 0x2002                        // 2002::/16 (6to4)
        || (segs[0] == 0x2001 && segs[1] == 0x0000) // 2001:0000::/32 (Teredo)
        || (segs[0] == 0x2001 && segs[1] == 0x0DB8) // 2001:db8::/32 (documentation)
}

pub fn parse_http_url(url: &str) -> Result<ParsedHttpUrl> {
    let (is_https, rest) = if let Some(r) = url.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = url.strip_prefix("http://") {
        (false, r)
    } else {
        bail!("Unsupported image URL scheme (only http:// and https:// allowed)");
    };

    if rest.is_empty()
        || rest.chars().any(|c| c.is_ascii_control() || c.is_ascii_whitespace())
    {
        bail!("Invalid characters in image URL");
    }

    let (authority, path_and_query) = match rest.find(|c| c == '/' || c == '?' || c == '#') {
        Some(idx) => {
            let tail = &rest[idx..];
            let no_frag = tail.split('#').next().unwrap_or("");
            let pq = if no_frag.is_empty() {
                "/".to_string()
            } else if no_frag.starts_with('/') {
                no_frag.to_string()
            } else {
                format!("/{}", no_frag)
            };
            (&rest[..idx], pq)
        }
        None => (rest, "/".to_string()),
    };
    if authority.contains('@') {
        bail!("Userinfo (@) is forbidden in image URL");
    }

    let (host, port) = if let Some(after_open) = authority.strip_prefix('[') {
        let Some((h, tail)) = after_open.split_once(']') else {
            bail!("Malformed IPv6 host in image URL");
        };
        let p = if let Some(ps) = tail.strip_prefix(':') {
            ps.parse::<u16>().context("Invalid port in image URL")?
        } else if tail.is_empty() {
            if is_https { 443 } else { 80 }
        } else {
            bail!("Malformed IPv6 authority in image URL");
        };
        (h.to_string(), p)
    } else if let Some((h, ps)) = authority.rsplit_once(':') {
        let p = ps.parse::<u16>().context("Invalid port in image URL")?;
        (h.to_string(), p)
    } else {
        (authority.to_string(), if is_https { 443 } else { 80 })
    };

    if host.is_empty() {
        bail!("Empty host in image URL");
    }
    let lower_host = host.to_ascii_lowercase();
    if lower_host == "localhost"
        || lower_host.ends_with(".localhost")
        || lower_host.ends_with(".internal")
        || lower_host.ends_with(".local")
    {
        bail!("SSRF blocked: forbidden local hostname '{}'", host);
    }

    Ok(ParsedHttpUrl {
        is_https,
        host,
        port,
        path_and_query,
    })
}

/// Resolve host DNS and verify EVERY returned IP is globally routable (SSRF-safe).
pub fn resolve_safe_socket_addr(parsed: &ParsedHttpUrl) -> Result<SocketAddr> {
    let addrs: Vec<SocketAddr> = (parsed.host.as_str(), parsed.port)
        .to_socket_addrs()
        .with_context(|| format!("DNS resolution failed for '{}'", parsed.host))?
        .collect();
    if addrs.is_empty() {
        bail!("No IP addresses resolved for '{}'", parsed.host);
    }
    for sa in &addrs {
        if is_forbidden_ip(sa.ip()) {
            bail!(
                "SSRF blocked: host '{}' resolved to forbidden IP {}",
                parsed.host,
                sa.ip()
            );
        }
    }
    Ok(addrs[0])
}

/// Fetch remote image safely with strict SSRF IP pinning, zero redirects, and 25 MiB cap.
pub fn fetch_safe_http_image(url: &str) -> Result<Vec<u8>> {
    let parsed = parse_http_url(url)?;
    let pinned = resolve_safe_socket_addr(&parsed)?;

    if !parsed.is_https {
        // Pure-Rust HTTP/1.0 fetch directly to the pinned validated IP (avoids chunked transfer framing).
        let mut stream = TcpStream::connect_timeout(&pinned, Duration::from_secs(10))
            .with_context(|| format!("HTTP connect failed to {}", pinned))?;
        stream.set_read_timeout(Some(Duration::from_secs(20)))?;
        stream.set_write_timeout(Some(Duration::from_secs(10)))?;

        let host_fmt = if parsed.host.contains(':') {
            format!("[{}]", parsed.host)
        } else {
            parsed.host.clone()
        };
        let host_hdr = if parsed.port == 80 {
            host_fmt
        } else {
            format!("{}:{}", host_fmt, parsed.port)
        };
        let req = format!(
            "GET {} HTTP/1.0\r\nHost: {}\r\nUser-Agent: NaiZi/1.1\r\nAccept: image/*\r\nConnection: close\r\n\r\n",
            parsed.path_and_query, host_hdr
        );
        stream.write_all(req.as_bytes())?;

        let mut raw = Vec::new();
        let mut limited = stream.take((MAX_IMAGE_BYTES + 65536) as u64);
        limited.read_to_end(&mut raw)?;

        let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
            bail!("Malformed HTTP response downloading image");
        };
        let hdr_str = std::str::from_utf8(&raw[..hdr_end]).unwrap_or("");
        let status_line = hdr_str.lines().next().unwrap_or("");
        if status_line.split_whitespace().nth(1) != Some("200") {
            bail!("HTTP image download rejected: {}", status_line);
        }
        let body = &raw[hdr_end + 4..];
        if body.is_empty() || body.len() > MAX_IMAGE_BYTES {
            bail!("Downloaded HTTP image out of bounds ({} bytes)", body.len());
        }
        return Ok(body.to_vec());
    }

    // HTTPS with pinned IP (`--resolve`) and `--max-redirs 0` to eliminate DNS-rebinding & redirect SSRF.
    let ip_str = match pinned.ip() {
        IpAddr::V6(v6) => format!("[{}]", v6),
        IpAddr::V4(v4) => v4.to_string(),
    };
    let resolve_arg = format!("{}:{}:{}", parsed.host, parsed.port, ip_str);
    let mut child = Command::new("curl")
        .args([
            "-fsSg",
            "--proto",
            "=https",
            "--max-redirs",
            "0",
            "--max-time",
            "20",
            "--max-filesize",
            "26214400",
            "--resolve",
            &resolve_arg,
            "--",
            url,
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .context("Failed invoking curl for HTTPS image URL")?;
    let mut body = Vec::new();
    if let Some(stdout) = child.stdout.take() {
        stdout
            .take((MAX_IMAGE_BYTES + 1) as u64)
            .read_to_end(&mut body)
            .context("Failed reading HTTPS image stream from curl")?;
    }
    if body.len() > MAX_IMAGE_BYTES {
        let _ = child.kill();
        let _ = child.wait();
        bail!("HTTPS image payload exceeded maximum allowed size ({} bytes)", MAX_IMAGE_BYTES);
    }
    let status = child.wait().context("Failed waiting for curl process")?;
    if !status.success() {
        bail!("Failed downloading HTTPS image URL: status {}", status);
    }
    if body.is_empty() {
        bail!("HTTPS image payload invalid size (0 bytes)");
    }
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssrf_blocks_all_private_loopback_and_metadata_ips() {
        for bad in [
            "127.0.0.1",
            "10.0.0.1",
            "172.16.5.10",
            "192.168.1.100",
            "169.254.169.254",
            "100.64.0.1",
            "0.0.0.0",
            "224.0.0.1",
            "::1",
            "fc00::1",
            "fe80::1",
            "::ffff:127.0.0.1",
            "::ffff:192.168.1.1",
            "::ffff:169.254.169.254",
        ] {
            let ip: IpAddr = bad.parse().unwrap();
            assert!(is_forbidden_ip(ip), "Expected forbidden IP: {}", bad);
        }
        for good in ["8.8.8.8", "1.1.1.1", "2606:4700:4700::1111"] {
            let ip: IpAddr = good.parse().unwrap();
            assert!(!is_forbidden_ip(ip), "Expected allowed public IP: {}", good);
        }
    }

    #[test]
    fn url_parser_blocks_schemes_localhost_userinfo_and_crlf() {
        assert!(parse_http_url("file:///etc/passwd").is_err());
        assert!(parse_http_url("http://localhost:8100/health").is_err());
        assert!(parse_http_url("http://meta.internal/secret").is_err());
        assert!(parse_http_url("http://user@example.com/a.png").is_err());
        assert!(parse_http_url("http://example.com/a.png\r\nX-Inject: 1").is_err());

        let ok = parse_http_url("https://example.com:8443/img/test.jpg?v=1").unwrap();
        assert!(ok.is_https);
        assert_eq!(ok.host, "example.com");
        assert_eq!(ok.port, 8443);
        assert_eq!(ok.path_and_query, "/img/test.jpg?v=1");
    }

    #[test]
    fn resolve_rejects_private_ip_literal_urls() {
        let p1 = parse_http_url("http://192.168.1.100:8100/health").unwrap();
        assert!(resolve_safe_socket_addr(&p1).is_err());
        let p2 = parse_http_url("http://169.254.169.254/latest/meta-data/").unwrap();
        assert!(resolve_safe_socket_addr(&p2).is_err());
    }

    #[test]
    fn ssrf_blocks_cgnat_multicast_and_documentation_ranges() {
        assert!(is_forbidden_ip("100.64.10.20".parse().unwrap()));
        assert!(is_forbidden_ip("100.127.255.254".parse().unwrap()));
        assert!(is_forbidden_ip("239.255.255.250".parse().unwrap()));
        assert!(is_forbidden_ip("255.255.255.255".parse().unwrap()));
        assert!(!is_forbidden_ip("93.184.216.34".parse().unwrap()));
    }
}
