# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Round 21 full benchmark matrix (2027-01-01): every
  operation re-raced vs memchr/aho-corasick/regex/fancy-regex/
  serde_json/csv/httparse/globset/foldhash/bincode/walkdir/
  ignore/ripgrep/JS; prefix-tail regex inlining fix
  (`status=\d+` 35.2 -> 2.61ms native, now beats regex
  crate); `copy_stream` stack buffer. Losses kept public
  in COMPETITOR_MATRIX.md round 21. Unreleased.
- `fast::Regex` compile cost (round 20): unanchored
  prefix-tail (`status=\d+`, `INFO(?!...)`), alternation
  (`ERROR|WARN|FATAL`), and exact-literal patterns no longer
  build the DFA byte-class table at compile time, and the
  Pike VM `seen` array allocates lazily — both were dead
  work on paths that resolve candidates without the DFA.
  Semantics unchanged; phone re-race owed.
- Mutation-survivor fix (reported by Zdgsd, issue #3):
  `agent_api` example stubs gained real bodies and real
  callers, and `typedcaps-check` now warns on
  declared-but-unexercised caps. Ships in the next release;
  issue stays open pending a harness re-run.
- `fast::Regex` API + speed (round 19): `find_iter`,
  `split`, `replace_all` (`$0`/`${0}`/`$$`), and
  `captures_len`; `count`/`find_from` skip lazy-DFA
  construction on prefix-tail and required-literal+plan
  paths that never use it. Factored alternation pair mask
  measured ~4x slower in Node and was reverted. Phone
  re-race owed; details in COMPETITOR_MATRIX.md round 19.
- `fast::Regex` speed (round 18): sampled single-byte
  anchor for literal scans — when a pattern byte is rare in
  the actual haystack (strided sample, <= 2%), one compare
  per block plus verify replaces the pair/triple prefilter
  (`k` in `worker-`, `F` in `INFO` in log text); explicit
  3-pair unroll in the alternation pair mask; compile-time
  byte-class table without a HashMap; iterator digit runs.
  Node/phone before/after and remaining losses in
  COMPETITOR_MATRIX.md round 18.
- `fast::Regex` speed (round 17): two-byte pair-mask
  alternation scan for 3+ literal alternatives (16-byte SIMD
  and SWAR; stray first bytes like the `F` in `INFO` no
  longer become `FATAL` candidates), first-byte-dispatched
  verify, and a precomputed prefix-tail descriptor for
  `[Lit][Run]` / `[Lit][Look exact-lit]` plans
  (`worker-\d+`, `INFO(?! user=alice)`). Phone-browser
  re-race and Node before/after in COMPETITOR_MATRIX.md
  round 17, losses included.

## [0.1.6] - 2026-12-29

### Added
- `fast::Regex` speed (round 16): 16-byte SIMD kernels for
  wasm `simd128` and aarch64 NEON mirroring the AVX2
  prefilters, streaming SWAR scalar fallbacks (incl.
  memchr-family jumps for 1–3-byte first-byte sets), a flat
  bytecode backtracker for backreference patterns (explicit
  stack, reused scratch, zero allocation per attempt), and
  generalized required-literal anchoring for unbounded-offset
  literals (`(\w+) \1`: ~24x native, ~38x WASM on the 10MB
  bench logs, identical counts/spans asserted). See
  COMPETITOR_MATRIX.md round 16.
- Strict typestate capability mode (`typedcaps::strict`,
  opt-in; crate-root tokens unchanged): unforgeable scoped
  tokens (Fs root confinement incl. symlink escapes,
  Env/Net/Exec allowlists), minting only via
  `unsafe { Root::ambient() }`, typestate `Builder::provide`
  with branded lifetimes (caps cannot escape or mix roots),
  `Needs<Cap>` bounds so undeclared use is E0277 with a custom
  `#[diagnostic::on_unimplemented]` message, attenuation
  (`subscope`/`subset`/`read_only`), revocation epochs
  (`Revoker`), `strict_needs!` macro_rules sugar (incl.
  `async fn`), and a std-only `block_on` for the
  async-inside-provide pattern. Compile-fail proofs in
  `compile_fail/strict_*`; runtime tests in `tests/strict.rs`;
  `examples/strict_caps.rs`. Compile-time discipline for
  cooperative code, seatbelt-closed — not a sandbox.
- Seatbelt tooling: `seatbelt/clippy.toml` disallowed
  methods/types/macros pack (HIR path resolution) +
  `scripts/seatbelt.sh` CI gate with `--self-test`, and
  `seatbelt/README.md` documenting limits. Checker upgrades:
  `use`-tree alias resolution (renames, grouped/plain leaf
  imports, globs), same-file `macro_rules!` propagation,
  `include_str!`/`env!` compile-time reads, `Root::ambient`
  mint sites, `--seatbelt`/`--require-forbid-unsafe`/`--json`
  flags, strict `Needs<Cap>` declaration recognition.

### Changed
- MSRV 1.70 -> 1.78 (`#[diagnostic::on_unimplemented]`
  stabilized in 1.78; strict-mode diagnostics depend on it).
- `compile_fail/*` manifests gained empty `[workspace]` tables
  (the bench workspace had broken `check_compile_fail.sh`).

### Benchmarks
- Phone WASM re-race (2026-12-29, 10MB log generated
  in-browser, identical match counts on all six patterns):
  3 wins / 3 losses vs JS RegExp. Wins: `status=\d+`
  8.7 vs 15.0ms, `(?<=status=)\d+` 18.3 vs 30.1ms,
  `(\w+) \1` 74.9 vs 102.9ms. Losses:
  `ERROR|WARN|FATAL` 7.6 vs 3.4ms, `worker-\d+` 13.4 vs
  12.0ms, `INFO(?! user=alice)` 7.5 vs 3.8ms.

## [0.1.5] - 2026-12-28

### Added
- `fast::Regex`: bounded backreference subset — numbered
  `\1`-`\9`, named groups `(?P<name>...)` / `(?<name>...)`
  referenced as `\k<name>` or `(?P=name)`. A backreference
  matches the exact bytes its group most recently captured
  (case-sensitive); a group that did not participate fails
  the backreference. The referenced group must be closed
  before the reference (no forward/self references), and
  backreferences may not appear inside lookaround nor
  reference a group defined inside lookaround — those are
  compile errors, not approximations. Patterns with a
  backreference run a bounded backtracking matcher (step
  budget per anchored attempt, recursion-depth cap; exceeding
  either fails that attempt instead of hanging, which can
  miss a match an unbounded engine would find) with the
  usual literal/first-byte prefilters; patterns without one
  keep the linear-time DFA/Pike/plan engines. No capture
  extraction API. The `search`/`tgrep` engine is unchanged
  and still rejects backreferences. Benchmarked against
  fancy-regex backreference shapes in COMPETITOR_MATRIX.md
  (round 15).
- `fast::Regex`: positive/negative lookahead `(?=...)` /
  `(?!...)`, nested and with alternation inside, as a
  zero-width anchored sub-match. Literal/first-byte prefilters
  still apply (a literal inside a positive lookahead is a
  required literal); lookahead patterns run the anchored plan /
  Pike VM instead of the lazy DFA. The
  `search`/`tgrep` engine is unchanged. Benchmarked against
  fancy-regex lookahead shapes in COMPETITOR_MATRIX.md
  (round 13).
- `fast::Regex`: positive/negative bounded-width lookbehind
  `(?<=...)` / `(?<!...)`. The inner pattern must have a
  finite maximum length (at most 1024 bytes); unbounded forms
  like `(?<=a+)` are a compile error, not an approximation.
  Fixed-width lookbehind tries exactly one start; variable
  bounded width tries every start in range and accepts any
  path ending exactly at the position. A literal inside a
  positive lookbehind is a required literal at a negative
  offset (suffix literals at an exact offset), so
  `(?<=status=)\d+` takes candidates from `status=`
  occurrences. The `search`/`tgrep` engine
  is unchanged and still rejects lookaround. Benchmarked
  against fancy-regex lookbehind shapes in
  COMPETITOR_MATRIX.md (round 14).

## [0.1.4] - 2026-12-28

### Changed
- `fast` literal search: shared rarest-pair/triple prefilter
  for span/count/find scans (absent-literal patterns like
  `zzqqx\d+` and `(foo|bar|baz)+qux` no longer pay triple
  shifted compares or first-byte memchr restarts), precomputed
  candidate verification, unrolled pair/triple absent scans,
  and streaming required-literal candidates for `.*<literal>`
  counts. Round 10 numbers in COMPETITOR_MATRIX.md.
- `fast` multi-literal (alternation) scan: Teddy nibble tables
  held in registers for the whole pass, checked-position count
  chosen by alternative rarity (two for rare starting pairs,
  three for common-letter alternatives), precomputed candidate
  verifiers, and streaming count without span allocation
  (`ERROR|WARN|FATAL` count 1.86 -> 1.13ms on the 10MB log
  bench). Round 11 numbers in COMPETITOR_MATRIX.md.
- `fast` literal scans (span/multi/count/pair/triple memchr):
  empty-block OR fast path, software prefetch removed, and
  alignr-shifted pair/triple compares (one load per block
  instead of overlapping shifted loads). Absent-literal count
  `zzqqx\d+` 0.38 -> 0.29ms on the 10MB log bench; full
  24-pattern table vs fancy-regex 24/24 in the cleanest run.
  Round 12 numbers in COMPETITOR_MATRIX.md.

## [0.1.3] - 2026-12-28

### Added
- `fast::Regex`: general regular expressions (Thompson NFA / Pike
  VM, linear time, leftmost-first, byte-oriented). Literals, `.`,
  classes, `\d\w\s` (+negations), anchors `^$\A\z\b\B`,
  greedy/lazy quantifiers incl. `{n,m}`, alternation, groups.
  Required-literal / first-byte prefilters; compile-once
  `is_match`/`find`/`count`. No backreferences/look-around/Unicode
  classes. Benchmarks vs the regex crate in COMPETITOR_MATRIX.md.
- `fast::Regex` performance: lazy DFA (subset construction over
  priority-ordered thread lists, cached transitions, assertion
  context, per-state SIMD skip tables) with exact leftmost-first
  semantics, AVX2 first-byte-set scan, Teddy multi-literal spans
  for literal alternation, whole-buffer spans for border-free
  prefixes, bounded-offset required literals, and a
  straight-line/class-run anchored fast path. Pike VM remains the
  fallback on DFA state overflow. Round 7 numbers in
  COMPETITOR_MATRIX.md.
- `fast::Regex` performance round 9: plan alternation-of-runs
  and repeat-of-sequence, run-then-literal occurrence
  positions, literal-occurrence count candidates, and
  required-literal existence pre-check. Benchmarked against
  fancy-regex (dev-dependency only) in COMPETITOR_MATRIX.md.

### Added
- Teddy prefilter (nibble-shuffle, up to 8 patterns) for
  multi-literal and case-insensitive search; whole-buffer AVX2
  span scans with 128-byte unroll + prefetch; single-file search
  work-stealing chunks, line-offset counting only when needed,
  mmap sequential/will-need advice; context ranges anchored at
  matched lines. Targeted matrix reruns win the previously
  flipping single-file cases (see OSS_BENCHMARKS.md round 5).
### Added
- Round 4 (all operations, incl. core): `fast::find_substring`
  (memmem equivalent), `fast::count_lines`, `fast::copy_stream`
  (256KiB stream copy, beats `std::io::copy` to sink);
  `count_substring` 1-byte patterns dispatch to `count_byte`.
  Integration test exercising every public operation together
  (`tests/integration_all.rs`). Core-op races vs fastrand/csv
  crate/manual equivalents in OSS_BENCHMARKS.md round 4.

### Changed
- `fast_hash` large-input: eight mum lanes over 128B strides
  (50MB ~2.5ms, ~tie foldhash; values change again, never stable).
- `Rng`: wyrand core (was splitmix64), `below` via Lemire
  multiply-high (sequence changes; seeds reproduce per release).
- Search: anchor-only scan for common/rare patterns (triple
  prefilter only mid-rarity anchors), inline candidate verify,
  streaming reader counts with the whole-buffer kernel.
  Runtime-detected AVX-512 was measured slower on the benchmark
  VM; compile-time AVX-512 paths (round 3) remain opt-in.
- `verify_model`: Fx-style integer hasher, index parent links,
  capacity reservation (beats hand BFS + std HashSet).
  `parse_item_id`: memchr scan (~3x). Refinement/RNG/view/Confirm
  accessors inlined; tokens/refinements measured ~1.0x manual.
- Competitor matrix round 3 (COMPETITOR_MATRIX.md): every operation
  vs every alternative (memchr/memmem/aho/regex, serde_json, toml,
  httparse, ignore/walkdir, globset, bincode, foldhash/fx/SipHash,
  rg/grep/find/cat/wc CLI). New `fast::count_byte`,
  `count_substrings`, `count_prefix_digits`, `glob_match`,
  `write_uvarint`/`read_uvarint`/`zigzag`; `fast_hash` 4-lane
  rewrite (50MB 19.6->3.0ms, **hash values changed**); AVX-512BW
  paths under compile-time target_feature; HTTP head single-scan.
  Honest losses: memmem/memchr sequential, foldhash large hash,
  cat/sendfile; no general regex engine yet.
- `typedcaps::search` + `tgrep` binary: rg-parity search (parallel
  walk, gitignore/hidden/binary, own regex NFA+DFA engine, context,
  count/files/only-matching, types/globs, mmap). 28-case matrix vs
  ripgrep 14.1.0, identical outputs, wins most cases on contended
  VM; single-file mmap mins still flip (see OSS_BENCHMARKS.md).
- `fast::memchr2`, `fast::count_byte`.
- Checker qualified-path resolution: transitive caps propagate only
  through scope-resolved callees (mod/impl/trait + file path);
  ambiguous/generic bare names produce no edge. Ripgrep audit
  7,470 -> 457 findings, direct counts unchanged.
- `fast::count_substring_parallel` / `count_substring_file_parallel`
  (parallel pread ranges, boundary-reconciled, identical results),
  rarest-byte anchor + 3-byte Teddy-lite AVX2 prefilter, whole-buffer
  AVX2 mask scan, 256KiB direct-read streaming. Beats ripgrep on
  identical 50MB literal-count workload (see OSS_BENCHMARKS.md).
- `fast::write_json_string`, `fast::csv_sum_column`,
  `fast::parse_http_request_head` / `http_header`, `examples/count`.
- Standard benchmark framework: `cargo run --release --example bench`
  (search/walk/JSON/hash/startup/binary; plain vs typedcaps vs fast;
  identical-output verification, interleaved rounds, min/median/p95,
  `--matrix` threads/chunk/dataset settings, JSON+markdown reports,
  machine info), BENCHMARKING.md guide for external projects, and a
  Benchmark results issue template.

## [0.1.2] - 2026-12-28

### Added
- `fast::count_substring_reader` / `count_substring_file`: streaming
  read+search (1MiB chunks, boundary-safe), ~2.5x Blood on 50MB search.
- `fast::walk_count_size` / `walk_count_size_parallel`,
  `fast::fnv1a`, `fast::fast_hash`.
- Checker: `use std::fs as f` alias detection, raw-string and
  char-literal stripping, identifier-boundary matching (no
  `myfs::read` false positives), more forbidden paths.
- README: one-crate clarification (core + `fast` module, no second
  version/feature flag).

## [0.1.1] - 2026-12-28

### Added
- Named capability tokens in `needs!` (`needs fs: Fs`) so bodies can
  forward tokens to other `needs` functions.
- `typedcaps::fast`: zero-dependency AVX2/SWAR memchr substring
  search and buffer-reuse JSON item writer/parser.
- BENCHMARKS.md: three-way Blood vs plain Rust vs Rust+typedcaps
  comparison with methodology.

### Fixed
- README badges (downloads/license added, CI badge pinned to main)
  and status section; stale crate-level docs.

## [0.1.0] - 2026-12-28

### Added
- Capability tokens (`Fs`, `Clock`, `Host`, `Net`, `Env`, `Exec`) with
  `needs!` / `fails` / `provide!` — missing or wrong token is a compile error.
- `typedcaps-check` lexical checker: catches undeclared IO in function
  bodies and transitive capability requirements through the call graph.
- Refinement types (`refinement!`, `refinement_const!`) with runtime and
  const-eval validation.
- Property tests (`prop_test!`) with deterministic seeds and shrinking.
- Verify blocks (`verify!`): explicit-state model checking with shortest
  counterexample paths.
- Confirmation tokens (`Confirm`, non-`Copy`) and view type aliases.
- Zero dependencies, zero runtime cost (tokens are zero-sized types).
