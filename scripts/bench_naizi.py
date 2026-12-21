#!/usr/bin/env python3
"""NaiZi v1.0.0 — Reproducible Cold Prefill, NIAH, Decode & Health Benchmark."""
import argparse
import json
import time
import urllib.request


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def post_sse(url: str, body: dict, timeout: int = 300):
    payload = dict(body, stream=True)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    chunks = []
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data: "):
                continue
            s = line[6:]
            if s == "[DONE]":
                break
            evt = json.loads(s)
            if evt.get("usage"):
                usage = evt["usage"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta", {}).get("content") or ""
                if delta:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks.append(delta)
    wall = time.perf_counter() - t0
    return "".join(chunks), (ttft or wall), wall, usage


def run_cold_niah(base_url: str, model: str, repeats: int, label: str):
    health_url = f"{base_url}/health"
    chat_url = f"{base_url}/v1/chat/completions"
    h0 = get_json(health_url)
    pfx0 = h0.get("prefix_cache_hits", 0)
    tag = f"NAIZI-{int(time.time())}-{label}"
    needle = f"CODE-{label}-{tag[-4:]}"
    para = (
        "Distributed inference on unified memory architectures aligns L2 cache locality, "
        "dual-rail RoCEv2 remote direct memory access framing, and block-scaled tensor core "
        "accumulation across symmetric compute nodes. "
    )
    blocks = [f"[{tag}-B{i:04d}] " + para for i in range(repeats)]
    blocks[repeats // 2] += f" ARCHIVE TOKEN: {needle}. "
    prompt = "\n".join(blocks) + "\nReturn the exact ARCHIVE TOKEN only."
    out, ttft, wall, usage = post_sse(
        chat_url,
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 32,
            "enable_thinking": False,
        },
    )
    h1 = get_json(health_url)
    pfx_delta = h1.get("prefix_cache_hits", 0) - pfx0
    pt = usage.get("prompt_tokens", 0)
    print(
        f"[{label}] prompt={pt} tok | TTFT={ttft:.3f}s ({pt/ttft:.1f} tok/s) | "
        f"E2E={wall:.3f}s ({pt/wall:.1f} tok/s) | pfx_delta={pfx_delta} | "
        f"NIAH={needle in out}"
    )


def run_decode(base_url: str, model: str):
    chat_url = f"{base_url}/v1/chat/completions"
    out, ttft, wall, usage = post_sse(
        chat_url,
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": "Derive the closed-form sum 1^2 + 2^2 + ... + n^2 by mathematical induction.",
                }
            ],
            "temperature": 0.0,
            "max_tokens": 256,
            "enable_thinking": False,
        },
    )
    ct = usage.get("completion_tokens", 0)
    dec_tps = ct / max(0.01, wall - ttft)
    print(
        f"[C=1 Math Decode] out={ct} tok | TTFT={ttft*1000:.1f} ms | "
        f"decode={dec_tps:.2f} tok/s | E2E={ct/wall:.2f} tok/s"
    )


def main():
    ap = argparse.ArgumentParser(description="NaiZi v1.0.0 Benchmark Suite")
    ap.add_argument("--url", default="http://127.0.0.1:8100", help="NaiZi server base URL")
    ap.add_argument("--model", default="deepseek-v4.1-flash", help="Model name")
    args = ap.parse_args()

    print("Health:", json.dumps(get_json(f"{args.url}/health"), indent=2))
    run_cold_niah(args.url, args.model, 560, "pp32K")
    run_cold_niah(args.url, args.model, 1120, "pp64K")
    run_decode(args.url, args.model)


if __name__ == "__main__":
    main()
