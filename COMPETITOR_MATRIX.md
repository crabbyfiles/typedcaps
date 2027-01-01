# Competitor matrix: every typedcaps operation vs every alternative

2026-12-28, round 3. Scope: each typedcaps operation compared
against existing alternatives, individually and working together.
This file is the honest scoreboard: wins, losses,
and gaps, per operation. Numbers are min ms on a contended shared
VM (1.5-core quota, other agents building); medians were often
2-10x mins. Identical outputs asserted for every in-process race
(hash/serialization formats differ by design, noted). Reproduce on
a quiet machine per BENCHMARKING.md. Dataset: 50MB log
(534,706 lines, 76,387 `ERROR`), 10k-file tree, 100k-200k records.

Crate versions raced (offline registry cache): memchr 2.8.4,
aho-corasick 1.1.5, regex 1.13.1, serde_json 1.0.157, toml 1.2.3,
httparse 1.10.1, ignore 0.4.34, walkdir 2.5.1, globset 0.4.21,
bincode 1.3.3, foldhash 0.2.0, rustc-hash 2.1.5. CLI: ripgrep
(system), GNU grep/find/ls/cat/wc. Round 1-2 (OSS_BENCHMARKS.md):
ripgrep 16.0.0, fd 10.5.2, tokei 15.0.0, bat 0.27.0 built from
source; Blood 0.0.25.

## Scoreboard

| operation | alternatives | typedcaps | best alternative | verdict |
|---|---|---|---|---|
| literal count file 50MB | rg, grep | **16.0 par / 20.7 seq** (r2) | rg 33.5 | **WIN** |
| literal count in-memory | memmem, regex, aho | seq 4.5-8.2, par 3.4-4.7 | **memmem 2.7-2.9** | LOSS seq; par ~tie |
| memchr first/absent | memchr crate, std | 1.56 | **memchr 1.49** | ~tie (AVX-512 native path added) |
| count byte / lines | memchr iter, wc, grep -c, tokei, scc, cloc | count_byte 3.1-3.7 | **memchr iter 1.3-1.7** | LOSS in-memory; WIN vs tokei (r1: 98 vs 1129, diff job) |
| multi-pattern count | aho-corasick, regex alt | **22.5-25.4** | aho 41-87, regex 34-90 | **WIN** (new count_substrings) |
| prefix+digits (`status=\d+`) | regex, fancy-regex | **16.6-18.2** | regex 32-34 | **WIN** (new count_prefix_digits) |
| general regex (10MB log count, round 8) | regex, fancy-regex | fast::Regex anchored tail plan + streaming candidate scans: `\d+` 20.6, worker-\d+ 3.7, status=\d+ 3.6, status-alt 3.7, ms=\d{2,3}\b 4.2, date 6.8, alt 1.4, `.*ERROR.*` 10.3, `[A-Z]{4,}` 10.4, user=\w+ 3.9, compile 1.6-4.5us (r6) | regex 1.13.1: `\d+` 52.3, worker 6.6, status=\d+ 6.4, status-alt 5.8, ms 5.1, date 9.2, alt 1.8, `.*ERROR.*` 32.7, `[A-Z]{4,}` 30.0, user 7.8 | **WIN all 12 patterns raced (identical counts asserted)**; fancy-regex raced round 9 (below) |
| walk count+size 10k | fd, find, ls, ignore, walkdir, jwalk | **par 8.7-17.7, seq 22-23.5** | ignore par 17.7-21.0, walkdir 31-35, fd 87 (r1, prints paths), find CLI 10.4 (count only, no size) | **WIN** vs crates; find count-only not like-for-like |
| cat/stream 50MB | bat, cat, std io::copy | 283.9 (r1) | bat 8611 (r1), cat CLI 9.0 to /dev/null (sendfile) | WIN vs bat; **LOSS vs cat/sendfile** |
| JSON serialize item | serde_json, simd-json, json crate | **5.5** | serde_json reuse 6.1-11.8 | **WIN** (specialized writer) |
| JSON parse field | serde_json struct/Value, simd-json | **3.2-4.9** | serde struct 14.4-17.6 | **WIN** (field extraction, not full parse) |
| JSON string escape | serde_json | 4.6-5.5 | **serde_json 4.3-4.8** | ~tie / slight LOSS |
| CSV sum column | csv crate, polars, plain | **5.9** | csv crate 21.0 (r4), plain 6.5 | **WIN** vs csv/plain; polars untested |
| TOML field sum | toml, taplo | **0.006 scan** | toml full parse 0.81-0.86 | WIN (scan, not full parse); taplo untested |
| HTTP head parse | httparse, hyper, axum, tokio | **20.9** (after single-scan rewrite) | httparse 20.5-26.7 | **WIN/tie** head-only; server throughput **untested** (needs load gen + quiet box) |
| hash 50MB | foldhash, ahash, fxhash, xxhash, SipHash | 2.96 (was 19.6) | **foldhash 2.26-2.34**, fx 5.3, sip 18 | LOSS to foldhash, WIN vs fx/sip; ahash/xxhash untested (not cached) |
| hash 100k small keys | foldhash, fx, SipHash | **0.27-0.29** | foldhash 0.38-0.41, fx 0.37-0.43, sip 2.3 | **WIN** |
| glob `**/*.rs` 100k | globset, glob, wax | **1.7** (was 18.0) | globset 6.9 | **WIN** (new glob_match, common shapes; no braces/classes) |
| serialize records 100k | bincode, rkyv, postcard | **varint 1.0** | bincode 1.6 | WIN vs bincode (new write/read_uvarint+zigzag; formats differ, varint smaller); rkyv untested, zero-copy read is a different job |
| checker audit | clippy/manual, Blood effects | direct precise; transitive noise collapsed r2 | — | no direct competitor; seatbelt not sandbox |
| capability tokens | plain Rust, Blood | ~1.0x plain (ZST) | Blood ergonomics | tie perf, WIN ergonomics-in-Rust |
| binary size / compile | Blood, plain | 282KB opt-z, fastest compile (r1) | **Blood 275KB** | ~tie |

## CLI races (spawn included, min/median ms, this round)

| race | results |
|---|---|
| count ERROR 50MB | grep -c lines 23.9 (lines, not matches — different output), rg -F 30.3, rg 35.8, grep -o\|wc 116.9; typedcaps count example 16.0-20.7 (r2) |
| walk list 10k | ls -R\|wc 10.1 (different output), find\|wc 10.4, rg --files\|wc 18.1; typedcaps walk count+size 8.7-17.7 in-process |
| cat 50MB >/dev/null | cat 9.0 (sendfile); bat 8611 r1 (highlighting job) |
| lines 50MB | wc -l 15.7, grep -c ^ 22.5, rg -c ^ 112.1; typedcaps count_byte 3.1-3.7 in-process |

Not installed on this VM (not raced this round): ag, ack, fd, bat,
tokei, scc, cloc — fd/bat/tokei numbers are round 1 built-from-
source. ag/ack are grep-class tools; grep + rg bracket them.

## What changed this round (optimizations + new operations)

- `fast_hash` rewritten: 4-lane mum over 64B strides + small-input
  paths. 50MB 19.6 -> 3.0ms; small keys 4.0 -> 0.27ms. **Output
  values changed** (hash was never a stable format).
- New `count_byte` (AVX2/AVX-512 mask-popcount line-count kernel).
- New `count_substrings` (multi-pattern; sum-of-singles fast path
  when patterns cannot overlap, leftmost-longest otherwise).
- New `count_prefix_digits` (`status=\d+` shape, no regex engine).
- New `glob_match` (`*`/`**`/`?`, allocation-free common shapes).
- New `write_uvarint`/`read_uvarint`/`zigzag`/`unzigzag`.
- `memchr` unrolled to 128B/iter; AVX-512BW paths for
  memchr/count_byte/count_substring under
  `cfg(target_feature = "avx512bw")` (build with
  `-C target-cpu=native`; runtime detection would need rustc
  >= 1.89 intrinsics, above MSRV 1.70 — documented tradeoff).
- `write_json_string` SWAR clean-span fast-forward.
- `parse_http_request_head` single-scan rewrite (no split/contains).

## Honest gaps / next targets

1. **memmem/memchr crate still wins** sequential in-memory search
   and byte count (their AVX-512 Teddy/VBMI kernels + runtime
   dispatch). Closing this needs either MSRV bump to 1.89+ for
   runtime-detected AVX-512, or a Teddy implementation at AVX2
   parity. Parallel typedcaps ties/wins wall-clock.
2. **General regex** dense-match and anchored-candidate losses
   closed in round 8 (tail plan + streaming scans, table below).
   Remaining: patterns outside the plan shape still take the
   DFA/Pike path per candidate; fancy-regex raced round 9 (below).
3. **foldhash wins large-input hash** by ~25%.
4. **cat/sendfile wins streaming copy**; typedcaps has no
   sendfile helper yet.
5. Untested (offline cache / no load gen): simd-json, csv crate,
   polars, taplo, ahash, xxhash, rkyv, jwalk, hyper/axum/tokio
   server throughput, ag/ack/scc/cloc CLI.
6. JSON string escape ~tie with serde_json; full JSON/TOML/CSV
   parse (vs field extraction/scan) not attempted — different job,
   claimed only as such.

## Round 4 additions

Core operations raced (OSS_BENCHMARKS.md round 4): capability
tokens and refinements ~1.0x manual/plain (zero-cost confirmed),
verify_model beats hand BFS, run_property beats manual gen loop,
find_substring/count_lines/copy_stream added (wins/ties above),
fast_hash 8-lane ~ties foldhash large, Rng switched to wyrand
after losing to fastrand (re-race owed). Integration test covers
every public operation together.

## Round 7 additions (regex optimization)

fast::Regex gained a lazy DFA (subset construction over
priority-ordered Pike thread lists, cached transitions keyed by
byte equivalence class + assertion context + injection, start-tag
propagation for unanchored search, per-state SIMD skip tables for
identity self-loops), an AVX2 nibble-table first-byte-set scan,
Teddy multi-literal spans for literal alternation, whole-buffer
literal spans for border-free prefixes, bounded-offset required
literals down to one rare byte (the `-` in a date), and a
straight-line/class-run anchored fast path that bails to the DFA
only at splits. Leftmost-first semantics are preserved exactly
(alternation and lazy quantifiers included); the Pike VM remains
the fallback on DFA state overflow. Linear time is kept: one
cached transition per byte in general scans.

10MB log (114k lines), count, 15 interleaved rounds, identical
counts asserted, min ms, contended VM as above. Before = round 6
engine measured in the same harness at the start of this round.

| pattern | count | before | round 7 | regex 1.13.1 | verdict |
|---|---|---|---|---|---|
| `status=\d+` | 114000 | 21.9 | 7.4 | 7.1 | ~tie |
| `\d{4}-\d{2}-\d{2}` | 114000 | 36.3 | **7.8** | 11.3 | WIN |
| `ERROR\|WARN\|FATAL` | 26823 | 10.2 | **1.9** | 2.6 | WIN |
| `.*ERROR.*` | 6705 | 778 | **18.3** | 35.5 | WIN |
| `[A-Z]{4,}` | 114000 | 16.8 | **8.6** | 28.9 | WIN |
| `\d+` | 1367998 | 289 | 175.9 | **51.7** | LOSS dense-match restart |
| `worker-\d+ status=\d+` | 0 | 18.4 | 8.5 | **3.9** | LOSS anchored DFA/candidate |
| `user=\w+` | 113999 | 98.7 | **7.6** | 8.8 | WIN |
| `zzqqx\d+` | 0 | 0.19 | **0.54** | 0.67 | WIN (noise-level) |
| `[a-z]+@[a-z]+\.com` | 0 | 0.33 | **0.24** | 0.67 | WIN required-literal existence |
| `status=(200\|404\|500)` | 85500 | 111 | 10.7 | **5.8** | LOSS anchored DFA/candidate |
| `\bERROR\b` | 6705 | 0.90 | 0.93 | 0.93 | tie |
| `ms=\d{2,3}\b` | 112730 | 22.8 | 8.2 | **5.9** | LOSS anchored DFA/candidate |

Differential vs regex crate (55 patterns x 59 haystacks incl.
deterministic random and log-like, find/count/is_match/all spans):
0 differences except `z*`-style empty matches immediately after a
non-empty match, where typedcaps count emits the empty match
(documented semantics, pre-existing) and regex find_iter does not.

## Round 8 additions (regex dense-match / anchored candidates)

fast::Regex gained an anchored tail plan: patterns shaped as a
sequence of literals, single classes, class runs, assertions,
and literal alternations compile to a flat plan interpreted
directly per candidate (bounded backtracking with a step cap,
bailing to the lazy DFA/Pike VM, so linear-time behaviour is
kept). Dense-match counts use a streaming AVX2 first-byte-set
candidate scan (128-byte blocks, resume from match end, no
per-match search restart). Literal candidate scans stream
occurrences through a callback instead of materializing spans,
and patterns of 3+ bytes use the shifted-triple prefilter.
Prefix candidates skip re-verifying the verified prefix.

10MB log, count, interleaved rounds, identical counts asserted
against regex 1.13.1 `find_iter().count()`, min ms, contended
shared VM (absolute times inflated; ratios indicative):

| pattern | count | round 8 | regex 1.13.1 | verdict |
|---|---|---|---|---|
| `\d+` | 1227240 | **20.6** | 52.3 | WIN 2.54x |
| `worker-\d+` | 102270 | **3.7** | 6.6 | WIN |
| `status=\d+` | 102270 | **3.6** | 6.4 | WIN |
| `status=(200|404|500)` | 76702 | **3.7** | 5.8 | WIN |
| `ms=\d{2,3}\b` | 101473 | **4.2** | 5.1 | WIN |
| `\d{4}-\d{2}-\d{2}` | 102270 | **6.8** | 9.2 | WIN |
| `ERROR|WARN|FATAL` | 8839 | **1.4** | 1.8 | WIN |
| `.*ERROR.*` | 1054 | **10.3** | 32.7 | WIN |
| `[A-Z]{4,}` | 102270 | **10.4** | 30.0 | WIN |
| `user=\w+` | 102270 | **3.9** | 7.8 | WIN |
| `\bERROR\b` | 1054 | **0.6** | 0.8 | WIN |
| `zzqqx\d+` (no match) | 0 | **0.5** | 0.7 | WIN |

Differential tests: plan interpreter vs Pike VM anchored ends
at every start position over 28 patterns, count vs iterated
find, plus the round 7 DFA-vs-Pike suite. Zero dependencies.

## Round 9 additions (regex vs fancy-regex)

fast::Regex plan gained alternation-of-class-runs
(`[A-Z]+|[a-z]+`), repeat-of-sequence (`(\d+-?)+`,
`(?:ERROR|WARN)+`, continuation-based backtracking with a
depth guard bailing to DFA/Pike), run-then-literal occurrence
positions instead of byte-by-byte length backtracking
(`.*status=`), count candidates from literal occurrences for
`<run><literal>` (`(\w+)=(\d+)`) and `.*<literal>` line starts,
required-literal existence pre-check, and fail-skip past a
leading greedy run. Zero runtime dependencies; fancy-regex
0.22.0 is a dev-dependency for the bench example only
(`bench/src/bin/bench_fancy.rs`).

10MB log (120,981 lines), count, 7 interleaved rounds,
identical counts asserted, min ms. Quiet-machine rerun was
attempted; the shared VM stayed contended (load ~2.4-4.4 on a
1.5-core quota, medians up to ~2x mins), so ratios are
indicative and absolute times inflated.

| pattern | count | round 9 | fancy-regex 0.22 | verdict |
|---|---|---|---|---|
| `\d+` | 1128973 | **22.2** | 154.4 | WIN |
| `worker-\d+` | 120981 | **4.9** | 14.1 | WIN |
| `status=\d+` | 120981 | **4.8** | 13.7 | WIN |
| `status=(200|404|500)` | 60415 | **6.2** | 11.7 | WIN |
| `ms=\d{2,3}\b` | 119813 | **5.4** | 12.0 | WIN |
| `\d{4}-\d{2}-\d{2}` | 120981 | **8.1** | 17.1 | WIN |
| `ERROR|WARN|FATAL` | 5272 | **1.4** | 1.8 | WIN |
| `.*ERROR.*` | 1230 | **1.6** | 33.4 | WIN |
| `[A-Z]{4,}` | 120981 | **6.7** | 45.6 | WIN |
| `user=\w+` | 120981 | **6.7** | 19.3 | WIN |
| `\bERROR\b` | 1230 | **0.56** | 0.63 | WIN |
| `zzqqx\d+` (no match) | 0 | 0.49 | **0.36** | LOSS absent-literal scan |
| `(\w+)=(\d+)` | 241962 | **24.8** | 101.4 | WIN (was 498 pre-round) |
| `(\d{4})-(\d{2})-(\d{2})` | 120981 | **8.1** | 17.4 | WIN |
| `[A-Z]+|[a-z]+` | 1250409 | **50.0** | 217.4 | WIN (was 576) |
| `\w+\s\w+` | 725886 | **66.7** | 114.3 | WIN |
| `.*status=\d+.*` | 120981 | **64.3** | 83.4 | WIN (was 298) |
| `(ERROR|WARN|INFO|FATAL)+` | 120981 | **11.8** | 18.0 | WIN |
| `(\d+-?)+` | 887011 | **109.3** | 183.6 | WIN (was 421) |
| `"[^"]*"` | 120981 | **7.6** | 17.6 | WIN |
| `.*?"` | 241962 | **25.8** | 129.5 | WIN |
| `[^\s]+@[^\s]+` (no match) | 0 | **0.28** | 32.6 | WIN |
| `(foo|bar|baz)+qux` (no match) | 0 | 1.83 | **0.92** | LOSS absent-literal scan |
| `status=[0-9]{3}\s+ms=[0-9]+` | 120981 | **8.6** | 19.5 | WIN |
| compile `status=\d+` | - | **9.6us** | 62.4us | WIN |
| compile `(\w+)=(\d+)` | - | **9.8us** | 925.7us | WIN |

Remaining losses are absent-literal scans, where the
substring/memchr kernels in the regex stack scan faster than
the in-crate AVX2 kernels under this quota. Note fancy-regex
also supports look-around/backreferences, which fast::Regex
does not; this race covers the shared subset only.

## Round 10: absent-literal scans

The two round-9 losses were absent-literal scans. Root causes:
the streaming span scan always paid triple shifted compares;
the required-literal pre-check anchored on the literal's first
byte (`qux` restarted memchr on every `q` in "request"/"query");
and the count scan rescanned its whole range in the tail loop
when no candidate had advanced the position. Fixes: a shared
prefilter choice (rarest adjacent pair — `qux` checks `ux`,
`zzqqx` checks `qx` — triple for all-common-letter patterns,
single byte only for uncommon punctuation; structural
patterns like `status=` check a triple in the
restart-per-candidate search, whose `s=` pair matches every
`key=`), precomputed masked-u64 candidate verification,
128-byte unrolled pair/triple/memchr2 absent scans,
single-streaming-pass fallback in `find_substring` when false
candidates keep restarting it, and a streaming required-literal
pass for `.*<literal>` count candidates.

Same setup as round 9 (10MB log, count, 7 interleaved rounds,
identical counts asserted, min ms). Quiet-machine rerun
attempted again; load stayed ~2.3-2.8 on the 1.5-core quota,
though medians tracked mins closely in this run.

| pattern | count | round 10 | fancy-regex 0.22 | verdict |
|---|---|---|---|---|
| `zzqqx\d+` (no match) | 0 | **0.39** | 0.42 | WIN (was 0.49 vs 0.36 LOSS) |
| `(foo\|bar\|baz)+qux` (no match) | 0 | **0.29** | 0.91 | WIN (was 1.83 vs 0.92 LOSS) |
| `.*status=\d+.*` | 120981 | **42.5** | 83.6 | WIN (streaming candidates) |
| `worker-\d+` | 120981 | **4.2** | 14.6 | WIN |
| `status=\d+` | 120981 | **4.2** | 14.2 | WIN |
| `user=\w+` | 120981 | **6.3** | 20.2 | WIN |
| `ms=\d{2,3}\b` | 119813 | **5.4** | 13.0 | WIN |
| `ERROR\|WARN\|FATAL` | 5272 | 1.86 | **1.75** | LOSS this run (round 9: WIN 1.4 vs 1.8; Teddy alt scan unchanged, within run-to-run noise) |

Full 24-pattern table this run: 23/24 WIN, the one loss
above. Absent-literal margins are small in absolute terms
(sub-millisecond) and flip with machine noise; the `qux`
shape (frequent first byte, absent literal) is the robust
win. fancy-regex still supports look-around/backreferences,
which fast::Regex does not; shared subset only.

## Round 11: alternation literal scan

`ERROR|WARN|FATAL` was the round-10 loss (1.86 vs 1.75,
within noise; a same-day rerun before this round measured
1.64 vs 1.74). The multi-literal Teddy scan reloaded its six
nibble tables from memory for every 32-byte block, always
checked three byte positions, rebuilt the candidate verifier
per candidate, and counting allocated a span vector. Fixes:
tables held in registers for the whole pass with the checked
position count as a const generic; position count chosen by
alternative rarity (rare starting pairs such as uppercase
level names check two positions, common-letter alternatives
keep three); precomputed per-pattern verifiers; streaming
count with no span allocation.

Same setup (10MB log, count, 7 interleaved rounds, identical
counts asserted, min ms; load ~3 on the 1.5-core quota,
medians tracked mins):

| pattern | count | round 11 | fancy-regex 0.22 | verdict |
|---|---|---|---|---|
| `ERROR\|WARN\|FATAL` | 5272 | **1.13** | 1.75 | WIN (was 1.86 vs 1.75 LOSS round 10) |
| `zzqqx\d+` (no match) | 0 | 0.38 | **0.36** | LOSS this run (sub-ms, flips with noise; round 10 WIN 0.39 vs 0.42) |
| `(foo\|bar\|baz)+qux` (no match) | 0 | **0.26** | 0.92 | WIN |
| `.*status=\d+.*` | 120981 | **44.1** | 84.9 | WIN |
| `worker-\d+` | 120981 | **4.18** | 14.02 | WIN |
| `status=\d+` | 120981 | **4.18** | 14.07 | WIN |
| `user=\w+` | 120981 | **6.22** | 19.56 | WIN |
| `(\d+-?)+` | 887011 | **85.7** | 107.1 | WIN |

Full 24-pattern table this run: 23/24 WIN, the one loss the
sub-millisecond absent-literal scan above. fancy-regex still
supports look-around/backreferences, which fast::Regex does
not; shared subset only.

## Round 12: absent-literal scan kernel

`zzqqx\d+` was the round-11 loss (0.38 vs 0.36, sub-ms).
Profiling the scan path against the crate's own kernels showed
the streaming span scan was ~35% slower than the plain
pair-memchr absent scan over the same data (0.38 vs 0.28ms):
it enumerated four masks per 128-byte block even when all were
zero, issued a software prefetch every block, and paid a
second overlapping shifted load per block for the pair/triple
compare. Fixes, applied to the span, multi-literal, count and
pair/triple memchr scans: one OR test skips the candidate loop
for empty blocks; software prefetch removed (measured slower
than the hardware prefetcher on in-cache data, scan is
sequential); shifted compares now derive the +1/+2 views from
the already-loaded blocks via permute/alignr (one load per
block, lane boundary corrected), with differential tests at
lane/block/unroll boundaries.

Quiet-machine rerun attempted repeatedly; the VM stayed
contended (load 2.4-8.8 on the 1.5-core quota across attempts).
The table below is the cleanest run (load ~2.4-2.8, medians
tracked mins); the same 24/24 outcome held in a second run
under load ~7-9. Same setup (10MB log, count, 7 interleaved
rounds, identical counts asserted, min ms):

| pattern | count | round 12 | fancy-regex 0.22 | verdict |
|---|---|---|---|---|
| `zzqqx\d+` (no match) | 0 | **0.29** | 0.33 | WIN (was 0.38 vs 0.36 LOSS round 11) |
| `(foo\|bar\|baz)+qux` (no match) | 0 | **0.25** | 0.93 | WIN |
| `ERROR\|WARN\|FATAL` | 5272 | **0.83** | 1.77 | WIN |
| `\bERROR\b` | 1230 | **0.39** | 0.51 | WIN |
| `.*ERROR.*` | 1230 | **1.47** | 32.81 | WIN |
| `worker-\d+` | 120981 | **4.44** | 14.25 | WIN |
| `status=\d+` | 120981 | **4.37** | 14.22 | WIN |
| `user=\w+` | 120981 | **6.38** | 20.44 | WIN |
| `.*status=\d+.*` | 120981 | **43.46** | 82.98 | WIN |
| `(\d+-?)+` | 887011 | **83.86** | 108.84 | WIN |

Full 24-pattern table this run: 24/24 WIN. The absent-literal
margin is still small in absolute terms (sub-millisecond) and
could flip on a differently loaded machine; the kernel gap
behind the earlier flips is closed. fancy-regex still
supports look-around/backreferences, which fast::Regex does
not; shared subset only.

## Round 13: lookahead in fast::Regex

`fast::Regex` now supports positive and negative lookahead,
`(?=...)` / `(?!...)`, including nesting and alternation inside.
It is a zero-width assertion evaluated by an anchored sub-match
at the current position (the inner pattern is itself a compiled
`Regex`); inner anchors see the full haystack. Patterns
containing lookahead skip the lazy DFA and run the anchored
plan / Pike VM, with literal and first-byte prefilters still
applied: a literal inside a positive lookahead counts as a
required literal (`\w+(?=@)` on a buffer with no `@` is an
absent-literal scan; `(?=\d{4}-)\d{4}` takes candidates from
`-` occurrences at the bounded offset), a failed leading
run + lookahead attempt skips the whole run, and
`<run>` + exact-literal lookahead (`\d+(?= ms=)`) takes
candidates from literal occurrences shifted back to the run
start. Not supported: lookbehind, backreferences, capture
extraction (including inside lookahead). The `search`/`tgrep`
engine is unchanged and still rejects lookaround. Cost note:
each position a thread reaches a lookahead pays an anchored
sub-match, so `(?=.*x)` attempted at every position is
quadratic in the worst case, as in backtracking engines.

Same 10MB log, count, 7 interleaved rounds, identical match
spans (not just counts) asserted against fancy-regex 0.22,
min ms (`cargo run --release -p typedcaps-bench --bin bench_lookahead`).
Two runs agreed; load ~0.5-1.7 during the cleaner runs:

| pattern | count | round 13 | fancy-regex 0.22 | verdict |
|---|---|---|---|---|
| `ERROR(?= user=)` | 1230 | **0.39** | 0.63 | WIN |
| `ERROR(?= user=\w+ worker-\d+ status=5)` | 432 | **0.48** | 0.81 | WIN |
| `INFO(?! user=alice)` | 96364 | **5.23** | 68.65 | WIN |
| `status=\d{3}(?= ms=)` | 120981 | **5.58** | 27.64 | WIN |
| `status=\d+(?!\d)` | 120981 | **5.75** | 68.12 | WIN |
| `\d+(?= ms=)` | 120981 | **8.19** | 22.30 | WIN |
| `user=\w+(?= worker-)` | 120981 | **7.93** | 37.11 | WIN |
| `worker-\d+(?= status=(?:200\|404))` | 40119 | **9.06** | 20.36 | WIN |
| `(?=ERROR)ERROR` | 1230 | **0.41** | 57.49 | WIN |
| `(?=\d{4}-)\d{4}` | 120981 | **9.30** | 197.34 | WIN |
| `ms=\d+(?!\d)` | 120981 | **6.19** | 73.89 | WIN |
| `\w+(?=@)` (no match) | 0 | 0.22 | 0.22 | TIE (absent-literal scan both sides) |

11/12 WIN, one sub-millisecond tie. fancy-regex still
supports lookbehind and backreferences, which fast::Regex
does not; shared subset only.

## Round 14: bounded-width lookbehind in fast::Regex

`fast::Regex` now supports positive and negative lookbehind,
`(?<=...)` / `(?<!...)`, for inner patterns with a finite
maximum length (at most 1024 bytes), including nesting,
alternation, and variable bounded width (`(?<=a{2,3})`,
`(?<=WARN |ERROR )`). Unbounded lookbehind (`(?<=a+)`,
`(?<=.*x)`) is a compile error, not an approximation;
fancy-regex accepts those shapes, fast::Regex does not.
Evaluation is a zero-width anchored sub-match ending exactly
at the current position: fixed width tries exactly one start,
variable width tries every start in range and accepts any
path ending at the position (`(?<=a|ab)c` matches `abc`).
Patterns containing lookaround skip the lazy DFA and run the
anchored plan / Pike VM, with prefilters still applied: a
literal inside a positive lookbehind is a required literal
at a negative offset, and a literal suffix of the inner
pattern sits at an exact offset (`(?<=status=)\d+` takes
candidates from `status=` occurrences, `(?<=\d{2,3} )\w+`
from space occurrences, `(?<=WARN |ERROR )\w+` from `R `
occurrences). Not supported: unbounded lookbehind,
backreferences, capture extraction (including inside
lookaround). The `search`/`tgrep` engine is unchanged and
still rejects lookaround.

Same 10MB log, count, 7 interleaved rounds, identical match
spans (not just counts) asserted against fancy-regex 0.22
where it completes, min ms
(`cargo run --release -p typedcaps-bench --bin bench_lookbehind`).
Load ~2 during the recorded run:

| pattern | count | round 14 | fancy-regex 0.22 | verdict |
|---|---|---|---|---|
| `(?<=status=)\d+` | 120981 | **6.06** | 136.24 | WIN |
| `(?<=status=)\d{3}` | 120981 | **5.42** | 134.81 | WIN |
| `(?<=ERROR )\w+` | 1230 | **0.44** | 111.65 | WIN |
| `(?<=user=)\w+` | 120981 | **8.02** | 114.89 | WIN |
| `(?<=worker-)\d+` | 120981 | **6.11** | 137.57 | WIN |
| `(?<=ms=)\d+` | 120981 | **6.52** | 96.18 | WIN |
| `(?<=status=(?:200\|404) )\w+` | 40119 | **8.51** | 730.08 | WIN |
| `(?<=WARN \|ERROR )\w+` (variable width) | 5170 | **43.80** | 729.00 | WIN |
| `(?<=\d{2,3} )\w+` (variable width) | 504238 | **51.59** | 516.91 | WIN |
| `(?<!DEBUG )status=\d+` | 120981 | **6.32** | 530.23 | WIN |
| `(?<!ERROR )\w+` | 2056677 | **78.53** | 356.04 | WIN |
| `\d+(?<=5)` | 186533 | **82.84** | 287.20 | WIN |
| `(?<=T\d{2}:)\d{2}` | 120981 | **5.38** | 571.68 | WIN |
| `(?<=msg=")\w+` | 120981 | **7.35** | 113.32 | WIN |
| `(?<=\$)\d+` (no match) | 0 | **0.23** | backtrack-limit error | WIN (fancy-regex does not complete) |

14/14 timed WIN, plus one shape fancy-regex does not
complete on this buffer. fancy-regex still supports
unbounded lookbehind and backreferences, which fast::Regex
does not; shared subset only. Lookahead bench re-run after
this change: no regression (11/12 WIN, one tie, as round 13).

## Round 15: bounded backreferences in fast::Regex

`fast::Regex` now supports a bounded backreference subset:
numbered `\1`-`\9`, named groups `(?P<name>...)` /
`(?<name>...)` referenced as `\k<name>` or `(?P=name)`. A
backreference matches the exact bytes its group most
recently captured (case-sensitive); a group that did not
participate fails the backreference. The referenced group
must be closed before the reference (no forward/self
references), and backreferences may not appear inside
lookaround nor reference a group defined inside lookaround
— compile errors, not approximations. No capture extraction
API.

Patterns containing a backreference cannot run on the
DFA/Pike/plan engines, so they run a backtracking matcher
over the AST with the usual literal/first-byte prefilters
locating candidate starts, single-class runs matched as
runs, and `<run><literal>` shapes jumping between literal
occurrences (including captured-text templates like
`.* \1=\2`). Backtracking is explicitly bounded: a step
budget per anchored attempt (`100_000 + 16 * remaining
bytes`) and a recursion-depth cap; exceeding either fails
that attempt instead of hanging, which can miss a match an
unbounded engine would eventually find — the same trade
fancy-regex makes with its backtrack limit, except this API
has no error channel, so the attempt simply fails. Patterns
without backreferences keep the linear-time guarantee. The
`search`/`tgrep` engine is unchanged and still rejects
backreferences.

10MB log extended with repeated fields at line end
(`repeat=<level> <user> <status> user2=<user>
w2=worker-<id>`, since backreference shapes need duplicated
text), count, 7 interleaved rounds, identical match spans
(not just counts) asserted against fancy-regex 0.22 where
it completes, min ms
(`cargo run --release -p typedcaps-bench --bin bench_backref`). VM
contended during the recorded run (medians well above
mins on several rows); ratios are min/min:

| pattern | count | round 15 | fancy-regex 0.22 | verdict |
|---|---|---|---|---|
| `(ERROR\|WARN\|INFO\|FATAL) .*repeat=\1` | 76419 | **83.32** | 934.33 | WIN |
| `(?P<lvl>ERROR\|WARN) .*repeat=\k<lvl>` | 3301 | **3.55** | 1087.77 | WIN |
| `(?<lvl>ERROR\|WARN\|FATAL) .*repeat=(?P=lvl)` | 3370 | **19.12** | 862.76 | WIN |
| `user=(\w+) .*user2=\1` | 76419 | **70.06** | 182.92 | WIN |
| `status=(\d+) .*repeat=\w+ \w+ \1` | 76419 | **83.38** | 218.91 | WIN |
| `worker-(\d+) .*w2=worker-\1` | 76419 | **73.19** | 131.41 | WIN |
| `([A-Z]+) .*repeat=\1` | 76419 | **60.67** | 203.49 | WIN |
| `(\w+) \1` | 4204 | **785.47** | 1220.51 | WIN |
| `(.)\1` | 166362 | **569.84** | 658.86 | WIN |
| `(\d+) .* \1` | 76419 | **280.10** | 1105.18 | WIN |
| `(FATAL) .*repeat=\1` | 69 | **0.50** | 72.95 | WIN |
| `msg="(\w+) \w+" .*repeat=\1` (no match) | 0 | **59.16** | backtrack-limit error | WIN (fancy-regex does not complete) |
| `(\w+)=(\w+) .* \1=\2` (no match) | 0 | **1389.03** | backtrack-limit error | WIN (fancy-regex does not complete) |

11/11 timed WIN, plus two no-match shapes fancy-regex does
not complete on this buffer. The two dense-candidate shapes
(`(\w+) \1`, `(.)\1`) are the closest, as expected: nearly
every position is a candidate and there is no literal
prefilter to exploit. fancy-regex still supports unbounded
lookbehind, forward/self backreferences, and backreferences
inside lookaround, which fast::Regex does not; shared
subset only.

## Round 16: SIMD16 prefilters, flat bytecode, generalized anchoring

The shapes where the engine was weakest were WASM/ARM (all
SIMD was AVX2-only, so prefilters fell back to scalar byte
loops) and backreference patterns whose required literal sits
at an unbounded offset (`(\w+) \1` attempted at every word
byte, allocating per attempt). Three changes:

- **16-byte SIMD kernels** (`src/fast_simd.rs`): memchr family,
  pair/triple, first-byte-set and Teddy scans ported to wasm
  `simd128` and aarch64 NEON, mirroring the AVX2 paths.
  Compile-time activation: wasm builds need
  `-C target-feature=+simd128` (ship a scalar build alongside,
  select with a `WebAssembly.validate` probe); NEON is
  baseline on aarch64. NEON is compile-checked
  (aarch64-apple-darwin / linux-android), not yet run on
  hardware. Scalar fallbacks stream (SWAR literal spans;
  memchr-family jumps for first-byte sets of 1–3 bytes)
  instead of restarting a substring search per occurrence.
- **Flat bytecode backtracker**: backreference patterns
  compile once to instructions executed with an explicit
  backtrack stack and reused scratch — zero allocation per
  anchored attempt after warm-up, no `dyn FnMut`
  continuations. Identical spans/counts asserted against
  per-start brute force over generated haystacks.
- **Generalized required-literal anchoring / Seek**: candidate
  generation for backreference patterns anchors on required
  literal occurrences (including unbounded-offset literals)
  instead of attempting at every first-set byte.

Native, deterministic 10MiB log, count, identical spans
asserted vs fancy-regex 0.22, min ms
(`cargo run --release -p typedcaps-bench --bin bench_tier01`):

| pattern | count | round 16 | fancy-regex | verdict |
|---|---|---|---|---|
| `(\w+) \1` | 90726 | **34.4** | 1277.0 | WIN 37x |
| `ERROR\|WARN` | 5663 | **0.88** | 1.86 | WIN |
| `worker` | 80679 | **0.76** | 2.82 | WIN |
| `(?<=status=)\d+` | 80678 | **3.83** | 136.9 | WIN |
| `(\w+) (\w+) \2` | 0 | completes | backtrack-limit error | WIN (fancy does not complete) |
| `([a-z]+) \1` | 90726 | **29.8** | 918.5 | WIN 31x |
| `(\w+) .*timeout \1` | 10048 | **101.3** | 6142.4 | WIN 61x |

Before/after on the round-15 extended log (10MB, 76,419
lines), count, identical counts asserted; shared VM heavily
contended, min ms over 7 rounds. Native x86_64:
`(\w+) \1` 649.9 → **27.3**, `(\w{2,4}) \1` 572.8 → **21.7**,
`(\w+)=(\w+) \1` 824.5 → **161.5**, `(\w+) (\w+) \1`
1094.1 → **275.7**, `.*repeat=\1` shape 50.2 → **24.8**,
`(.)\1` 459.5 → **278.8**, `worker` 3.56 → **1.12**,
`ERROR|WARN` 0.76 → 0.77 (tie, AVX2 already).

WASM in Node/V8, before-scalar → after-scalar / after-simd128,
JS RegExp on the same corpus, identical counts asserted
against JS:

| pattern | before | after scalar | after simd128 | JS | verdict |
|---|---|---|---|---|---|
| `(\w+) \1` | 1315.4 | **34.2** | **34.3** | 88.2 | WIN 38x, beats JS |
| `ERROR\|WARN` | 13.2 | 4.9 | **3.9** | 4.4 | WIN simd128 |
| `ERROR\|WARN\|FATAL` | 16.3 | 10.2 | 6.4 | **5.4** | better, still LOSS vs JS |
| `worker` | 38.2 | 6.9 | **2.6** | 13.1 | WIN, beats JS |
| `(?<=status=)\d+` | 12.6 | 9.1 | **6.3** | 33.5 | WIN, beats JS |
| `(\w+)@\1` | 1.3 | 1.3 | **0.3** | 110.4 | WIN |
| `status=\d+` | 11.3 | 9.6 | **5.0** | 9.0 | WIN |
| `\d+` | 35.2 | 34.1 | **26.8** | 65.3 | WIN |
| `(\w+)=(\w+) \1` | 1580.5 | 201.2 | 202.0 | **133.6** | 7.8x better, still LOSS vs JS |
| `(ERROR\|WARN\|INFO\|FATAL) .*repeat=\1` | 134.2 | 46.7 | 34.8 | **20.7** | 3.9x better, still LOSS vs JS |

Honest gaps: dense-candidate backtracking shapes still lose
to a JIT (`(\w+)=(\w+) \1`, `.*repeat=\1` in WASM);
multi-literal alternation in WASM trails JS even with
simd128 on this corpus; NEON has no on-hardware numbers yet.
No capture-extraction API and no Unicode classes were added;
both remain documented non-goals of the byte-oriented engine
(capture spans are recorded internally by the backtracker, so
extraction is an API-design task; Unicode classes would need
a UTF-8 decoding layer the plan/DFA engines do not have).

## Round 17: phone re-race, pair-mask alternation, prefix tails

Round 16 shipped to the site demo and was re-raced on a phone
browser (simd128 build, the site's generated 10MB log, count,
identical counts vs JS RegExp). Single run per pattern, as
the demo then measured:

| pattern | count | WASM | JS | verdict |
|---|---|---|---|---|
| `ERROR\|WARN\|FATAL` | 36483 | 7.6 | **3.4** | LOSS |
| `worker-\d+` | 109450 | 13.4 | **12.0** | LOSS |
| `status=\d+` | 109450 | **8.7** | 15.0 | WIN |
| `INFO(?! user=alice)` | 36484 | 7.5 | **3.8** | LOSS |
| `(?<=status=)\d+` | 109450 | **18.3** | 30.1 | WIN |
| `(\w+) \1` | 109450 | **74.9** | 102.9 | WIN |

Methodology correction from the same session:
`ERROR|WARN|FATAL` on the first run after a page reload was
WASM 7.6 vs JS 25.3ms; the next runs were WASM 7.6 vs JS
3.4ms. The JS first run carries RegExp compile + JIT warmup,
the WASM time is stable. The site race now reports
steady-state (warmup runs for both engines, median of
alternating timed runs) as the headline and shows the first
run separately, labelled; the first-run JS number is not a
headline anywhere.

Three changes target the losses:

- **Pair-mask alternation scan** (16-byte SIMD and SWAR):
  three or more literal alternatives use a two-byte mask —
  OR over alternatives of `eq(chunk, p[0]) & eq(chunk+1,
  p[1])`, one bitmask extract per block — instead of a
  first-byte eq-OR. The first-byte mask admitted every stray
  first byte as a candidate (the `F` of every `INFO` line
  was a false `FATAL` candidate, ~55k of them on this log)
  and paid an eq+bitmask chain per alternative per block.
  Verify is dispatched on the candidate's first byte.
  Two-alternative scans (`ERROR|WARN`) keep the first-byte
  mask, now combined in-vector before one extract.
- **Prefix-tail descriptor**: plan shapes `[Lit][Run]`,
  `[Lit][Look exact-lit]`, and `[Lit]` alone are precomputed
  at compile time, so a prefix-scan candidate
  (`worker-\d+`, `INFO(?! user=alice)`) runs its tail check
  directly instead of walking the plan and re-verifying the
  literal/prefix relationship per candidate.
- Clippy: `manual_div_ceil` (2 sites) and a `never_loop`
  error in the backtracker fixed; no behaviour change.

WASM in Node/V8 (simd128), the site's generated 10MB log,
count, identical counts asserted against JS RegExp, min ms
over 15 interleaved rounds, best of two sessions, shared VM
heavily contended:

| pattern | count | before | after | JS | verdict |
|---|---|---|---|---|---|
| `ERROR\|WARN\|FATAL` | 36483 | 5.19 | **2.84** | 4.35 | WIN, was LOSS |
| `worker-\d+` | 109450 | 5.78 | **3.89** | 7.01 | WIN, wider |
| `status=\d+` | 109450 | 6.18 | **4.28** | 6.97 | WIN, wider |
| `INFO(?! user=alice)` | 36484 | 4.48 | **2.79** | 3.50 | WIN, was LOSS |
| `(?<=status=)\d+` | 109450 | 8.56 | **8.14** | 32.32 | WIN, held |
| `(\w+) \1` | 109450 | **41.34** | 42.03 | 126.12 | WIN, held (tie) |
| `ERROR\|WARN` | 36483 | 2.97 | **2.60** | 3.39 | WIN, wider |
| `worker` | 109450 | **1.97** | 2.08 | 2.16 | WIN, held (tie) |

`worker-\d+` already won in Node before this round; the
phone loss was a single-run measurement. The phone numbers
above are the pre-round build — a steady-state phone
re-race of the new build is still owed, and Node ratios do
not transfer to phone silicon automatically.

Honest gaps: the scalar WASM build (no simd128) still loses
to JS on this log (`ERROR|WARN|FATAL` 10.45 vs 4.94,
`INFO(?! user=alice)` 5.01 vs 3.66, `worker` 4.87 vs 2.20,
min ms, same session conditions); dense-candidate
backreference shapes still trail the JS JIT (round 16);
NEON still has no on-hardware numbers — the phone race is
WASM simd128 in a browser, not native NEON.

## Round 18 (2026-12-29): sampled anchor, phone-Chrome losses

Razr Chrome steady-state (round 17) lost `status=\d+`
5.3 vs JS 4.2, `ERROR|WARN|FATAL` 4.2 vs 3.35,
`INFO(?! user=alice)` 3.6 vs 3.0, worker tie 4.5 vs 4.3.
Diagnosis: static rarity tables cannot know `k` occurs only
inside `worker-` and `F` only inside `INFO` in log text, so
those scans paid pair compares per block; alternation paid
Vec-iteration in the pair mask; every race recompiles the
pattern, and byte-class construction allocated a HashMap.
Fixes: sampled single-byte anchor (strided sample, <= 2%
frequency) for literal scans on AVX2/16-byte/SWAR paths,
explicit 3-pair unroll, stack byte-class table, iterator
digit runs. Rejected after measuring: any-true group skip
(horizontal reduction + serial OR fold regressed Node),
factored pair mask via nested Vecs (regressed alternation),
Boyer-Moore-Horspool for `status=` (much slower in WASM).

Node/V8 simd128 before/after, same session, min ms,
identical counts, heavily contended VM (indicative):
alternation 2.80 -> 2.16, worker 3.93 -> 3.44,
lookahead 2.76 -> 2.06, status ~4.3 -> ~4.4 (no gain),
lookbehind/backreference held. Scalar worker improved
7.19 -> 6.36 min; other scalar patterns noise-level.

Razr Chrome re-race, round-18 site build, simd128,
4 refresh cycles x cold + 2 warm (72 races), median of
race medians, identical counts every race:

| pattern | round 17 WASM/JS | round 18 WASM/JS | verdict |
|---|---|---|---|
| `ERROR\|WARN\|FATAL` | 4.2 / 3.35 | 3.2 / 2.9 | LOSS, gap narrowed |
| `worker-\d+` | 4.5 / 4.3 | 4.45 / 4.5 | TIE |
| `status=\d+` | 5.3 / 4.2 | 5.6 / 4.3 | LOSS, not fixed |
| `INFO(?! user=alice)` | 3.6 / 3.0 | 3.0 / 3.0 | TIE, was LOSS |
| `(?<=status=)\d+` | 10.1 / 19.55 | 10.9 / 20.25 | WIN |
| `(\w+) \1` | 53.7 / 76.1 | 53.6 / 75.65 | WIN |

Cold and warm medians were identical per pattern.
`status=\d+` remains the open loss: every pattern byte is
common in log text (rarest 3.1%), so no rare anchor exists
and the pair scan plus 109k verify/tail steps trails
Irregexp on phone silicon while winning in Node.

## Round 19 (2026-12-29): lazy DFA, API surface, factored mask rejected

Diagnosis for the remaining phone losses (`status=\d+`,
`ERROR|WARN|FATAL`): the scan kernels were not the whole
story. `Regex::count` built a lazy DFA (`Dfa::new`: 16
assertion-context closures + HashMap state interning) on
every call, including prefix-tail shapes (`status=\d+`,
`worker-\d+`, `INFO(?! user=alice)`) and required-literal+
plan shapes (`(?<=status=)\d+`) whose candidates are
resolved by the tail/plan interpreter and never touch the
DFA. The race shape is compile+count per run, so setup
cost is part of the measured time. Fix: skip DFA
construction on those paths in `count` and `find_from`
(the DFA is an optimization only; anchored attempts fall
back to Pike, identical spans/counts asserted).

Node/V8 simd128, site 10MB log, identical counts vs JS
RegExp, interleaved A/B in one process, min ms over 21
rounds, heavily contended VM (indicative):

| pattern | round 18 | round 19 | JS | verdict |
|---|---|---|---|---|
| `ERROR\|WARN\|FATAL` | 2.01 | 2.01 (unchanged path) | 5.17 | WIN Node; phone LOSS stands |
| `worker-\d+` | 3.48 | 3.42 | 8.00 | WIN |
| `status=\d+` | 4.50 | 4.44 | 7.52 | WIN Node; phone LOSS stands |
| `INFO(?! user=alice)` | 2.10 | 2.08 | 4.44 | WIN |
| `(?<=status=)\d+` | 9.55 | 8.84 | 31.98 | WIN, wider |

Rejected after measuring: factored 3-pair alternation
mask (`(E&R) | ((W|F)&A)`, 5 compares instead of 6) —
the explicit form with sharing decided once measured
~4x slower in Node (2.01 -> 7.94ms min); the branch +
indexing inside the per-block closure costs more than
the saved compare. Reverted; alternation scan unchanged.

Phone re-race: owed, not run this round (device reserved
for other work). Round-18 phone verdicts stand until
re-measured: alternation and status lose on Razr Chrome,
worker/lookahead tie, lookbehind/backreference win.

API surface (gap audit vs `regex`/`fancy-regex`/ripgrep/
Blood): `fast::Regex` gains `find_iter`, `split`,
`replace_all` (`$0`/`${0}`/`$$` expansion), and
`captures_len`. Still missing, prioritized: capture
extraction (groups exist for backreferences; no
`captures()` yet), inline flags `(?imsx)` + builder,
engine unification (`fast::Regex` text anchors +
lookaround/backrefs vs `search` line anchors + `-i` +
POSIX), Unicode classes, unbounded lookbehind,
backrefs inside lookaround. README refreshed (it still
said v0.1.2/MSRV 1.70 and never mentioned the regex
engine, `search`, or `tgrep`).

## Round 21 (2027-01-01): full matrix re-run, prefix-tail inline fix

Every operation re-raced fresh on current main (contended shared
VM, AMD EPYC, 4 vCPU visible, rustc 1.100.1; min/med ms,
interleaved, identical outputs asserted). New harness:
`bench/src/bin/bench_matrix.rs` (bench crate only; library stays
zero-dependency) racing memchr/memmem, aho-corasick, regex,
serde_json, csv, httparse, globset, foldhash, rustc-hash,
bincode, walkdir, ignore. Plus bench_fancy/lookahead/lookbehind/
backref/tier01 vs fancy-regex, `scripts/rg_matrix.py` tgrep vs
ripgrep 14.1.0, and Node JS RegExp steady-state (warmup dropped,
never cold). Blood not installed on this VM; round 1-3 Blood
numbers stand. Phone/Razr re-race owed.

Headline fix: prefix-tail regex (`status=\d+`, `worker-\d+`,
`user=\w+`, `ms=\d+`) measured 34-38ms native vs regex crate
7-12ms — a real loss the phone races had masked. Root cause:
per-candidate tail resolution was not inlining into the literal
span scan closure (~285ns/candidate). `#[inline(always)]` on
`run_anchored_prefixed`/`plan_run_len` plus skipping the empty
suffix check: status 35.2 -> 2.61ms, worker 34.0 -> 2.82,
user 35.6 -> 4.58, ms 37.8 -> 2.9. All now beat the regex
crate (7.40/7.62/11.38) and fancy-regex. `copy_stream` no
longer heap-allocates its buffer (32KiB stack).

Matrix (10MB log, 120,981 lines; min ms ours/alt):
WIN: count_substrings vs aho 1.16/2.72; count_prefix_digits
3.95/7.24; regex 13 of 14 patterns vs regex crate (worker,
status, user, alt, ms, date, ERROR|WARN|FATAL, .*ERROR.*,
[A-Z]{4,}, \bERROR\b, (\w+)=(\d+), [A-Z]+|[a-z]+, \d+);
find_substring absent 0.24/0.33; fast_hash vs fx 0.53/1.16,
vs SipHash 0.52/3.99, tie foldhash large 0.50/0.51;
write_item_json 5.51/32.75, parse_item_id 1.30/5.73 vs
serde_json; csv_sum 5.65/19.40; http head 8.20/15.64 vs
httparse; glob 2.08/8.03 vs globset; uvarint 0.59/1.30 vs
bincode; walk 23.06/31.40 vs walkdir, par 12.44/20.18 vs
ignore.
TIE: memchr absent, count_byte/count_lines vs memchr iter
(0.41/0.40), count_substring vs memmem (0.35/0.37).
LOSS (kept public): absent-literal regex `zzqqx\d+`
0.95/0.33 vs regex crate (span kernel ~11GB/s vs Teddy-class
absent scan; count_substring same pattern 0.29ms, so the gap
is the span path); fast_hash 100k small keys 0.33/0.27 vs
foldhash; write_json_string 7.94/5.79 vs serde_json (short
escape-dense strings; SWAR re-entry measured worse, reverted);
copy_stream 0.66/0.35 vs io::copy (std slice->Vec
specialization; generic copy cannot match on stable);
count_substring parallel on 10MB loses to sequential memmem
under contention (thread spawn not amortized at this size).

fancy-regex: lookahead 11W/1T, lookbehind 14W + 1 fancy
error, backref 11W + 2 fancy errors, tier01 6W + 1 error.
General set losses only status=\d+/user=\w+/zzqqx pre-fix;
post-fix status/user win (above), zzqqx loss stands.

tgrep vs ripgrep 14.1.0, 28 cases identical output:
25 wins, 3 losses (many-small tree -n 0.87x, binary lines
msg 0.46x, regex tree many 0.81x). Literal count 50MB
9.1/30.0, case-insensitive 22.5/989.2.

JS RegExp steady-state (Node, similar 10MB log, counts differ
by dataset so indicative): alternation 6.26, worker 11.67,
status 8.36, lookahead 8.92, lookbehind 33.17, backref
117.93 min ms — native typedcaps wins all six shapes;
WASM/phone verdicts unchanged from round 20 (3W/3L Razr
Chrome) until re-raced on device.

Tests: 54 unit + 16 checker + 3 + 6 strict + 7 integration
passed. Publish held; this round is unreleased.
