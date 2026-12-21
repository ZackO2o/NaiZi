## Summary
<!-- Briefly describe what this PR changes and why. -->

## Security & Quality Checklist (Required Before Merge)
- [ ] **No secrets or internal infrastructure**: Zero API tokens, SSH keys, private IPs, or internal hostnames committed.
- [ ] **Static Quality Gate**: `0` runtime production `.unwrap()` / `.expect()` / `panic!()`, all `unsafe` blocks documented with `// SAFETY:`, `RUSTFLAGS="-D warnings"` clean.
- [ ] **Unit & Integration Tests**: `NAIZI_STUB_FFI=1 RUSTFLAGS="-D warnings" cargo test --workspace` passes locally.
- [ ] **Blackwell SASS Gate** *(if CUDA `.cu`/`.cuh` modified)*: `python3 scripts/audit_sass.py target/release/naizi` confirms `spills=0`.
- [ ] **License Compliance**: Contribution complies with [MITNC-1.0](../LICENSE).
