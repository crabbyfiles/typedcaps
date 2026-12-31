# typedcaps

[![crates.io](https://img.shields.io/crates/v/typedcaps.svg?style=flat&cacheSeconds=300)](https://crates.io/crates/typedcaps) [![downloads](https://img.shields.io/crates/d/typedcaps.svg?style=flat&cacheSeconds=300)](https://crates.io/crates/typedcaps) [![docs.rs](https://docs.rs/typedcaps/badge.svg?style=flat)](https://docs.rs/typedcaps) [![CI](https://github.com/crabbyfiles/typedcaps/actions/workflows/ci.yml/badge.svg?branch=main&style=flat)](https://github.com/crabbyfiles/typedcaps/actions/workflows/ci.yml) [![license](https://img.shields.io/crates/l/typedcaps.svg?style=flat&cacheSeconds=86400)](LICENSE)

**Typed capabilities for Rust: declare what a function needs, prove what it does.**

MIT licensed. Zero dependencies, `macro_rules!` only, works offline in
any Cargo project. Inspired by the Blood language's effects/verification
ideas, implemented as a layer on stable Rust — no Blood installed, no
runtime cost, rustc soundness underneath.

```toml
[dependencies]
typedcaps = "0.1"
```

**Status:** v0.1.6 published on crates.io, CI green
(stable + MSRV 1.78 + fmt/clippy + docs), MIT, zero dependencies.
Docs live at https://docs.rs/typedcaps. `main` may be ahead of the
published crate; benchmark rounds after 0.1.6 are unreleased until
the next publish.

## One crate, not two versions

typedcaps is a **single crate**. There is no separate "fast
edition", no feature flag to enable, and no second package:

- **Core** — capability tokens, checker, refinements, property
  tests, verify blocks (sections 1-6 below).
- **`typedcaps::fast` module** — optional-to-call fast helpers
  (streaming substring search, AVX2/SWAR memchr, buffer-reuse JSON,
  parallel tree walk, fast hash) in the same crate, always included.
- **`typedcaps::fast::Regex`** — byte-oriented regex engine with
  lookahead, bounded lookbehind, and backreferences, SIMD
  prefilters (AVX2 / wasm simd128 / NEON), and a linear-time
  DFA/Pike core for non-backreference patterns:
  `find` / `count` (0.1.6); `find_iter` / `split` /
  `replace_all` / `captures_len` are on main, unreleased
  (round 19, not in the published 0.1.6 crate).
  Capture extraction and Unicode classes are not yet exposed
  (see COMPETITOR_MATRIX.md for honest per-pattern wins/losses
  vs JS RegExp, `regex`, `fancy-regex`, and ripgrep).
- **`typedcaps::search` + `tgrep`** — line-oriented search engine
  and grep-style binary (case-insensitive, POSIX classes) built
  on the same prefilters. Note the two engines differ today:
  `fast::Regex` anchors are text anchors and it has
  lookaround/backrefs; `search` is line-oriented with `-i`.

Existing Rust programs run unchanged; adopt guarantees
function-by-function. Helpers you never call are removed by the
linker, so the `fast` module costs nothing when unused.

## Features

### 1. Capabilities: `needs` / `fails` / `provide!`

Zero-sized tokens `Fs`, `Clock`, `Host`, `Net`, `Env`, `Exec`. A
function declares requirements; callers must hold the tokens, minted
only inside a `provide!` scope (the grant point).

```rust
needs! {
    fn read_label(path: &str) needs Fs fails [std::io::Error] -> String {
        std::fs::read_to_string(path)
    }
}
let label = provide!(fs: Fs => read_label("config.toml", fs));
```

Missing token = compile error. Wrong token = compile error.
(`compile_fail/` + `./check_compile_fail.sh` prove both.)

### 1b. Strict typestate mode (`typedcaps::strict`, opt-in)

For code that wants the type system to carry the whole
discipline: unforgeable scoped tokens (private fields, not
`Clone`/`Copy`), minting only via `unsafe { Root::ambient() }`
(so `#![forbid(unsafe_code)]` consumer crates cannot mint), a
typestate builder whose `provide` hands the closure a `Caps`
type recording exactly what was granted, branded lifetimes so
caps cannot escape the scope or mix across roots, runtime
scope (Fs root confinement incl. symlink escapes, Env/Net/Exec
allowlists), attenuation (`subscope`/`subset`/`read_only`),
and revocation. Requirements are bounds, so undeclared use is
E0277 transitively through ordinary signatures — with a custom
diagnostic naming the fix:

```rust
use typedcaps::strict::{Fs, Needs, Root};
fn load<'b, C: Needs<Fs<'b>>>(ctx: &C) -> std::io::Result<String> {
    ctx.cap().read_to_string("config.txt")
}
let root = unsafe { Root::ambient() }; // audited entry point only
let text = root.builder().grant_fs(dir).provide(|ctx| load(&ctx));
// grant only Clock instead and `load(&ctx)` fails:
//   error[E0277]: capability not granted: `Caps<...>` does not
//   provide `typedcaps::strict::Fs<'_>`
```

`strict_needs! { fn load(path: &str) needs (fs: Fs), Clock as ctx -> String { ... } }`
is optional `macro_rules!` sugar generating those bounds
(zero dependencies; an attribute proc-macro would only be
sugar too — enforcement is the bounds). Async `Needs` fns are
driven inside `provide` (`strict::block_on` or your runtime);
returning a future that captures the caps does not compile.
Proof: `compile_fail/strict_*` (undeclared Fs, forge, escape,
safe-mint, mix-roots) + `tests/strict.rs` +
`examples/strict_caps.rs`. This is compile-time discipline for
cooperative code, seatbelt-closed — **not a sandbox**:
ambient safe `std` bypasses any token, which is what the
seatbelt below is for.

### 2. Checker: `typedcaps-check`

Macros enforce the call boundary; the checker enforces bodies and
transitivity. Pure-std lexical scanner (no syn — see tradeoff below):

```sh
cargo run --bin typedcaps-check -- src/
# src/lib.rs:42: error: fn `sneaky` uses Fs (`std::fs`) but does not declare `needs Fs`
# src/lib.rs:57: error: fn `top` transitively needs Fs via `middle` but does not declare `needs Fs`
```

Catches undeclared `std::fs` / `TcpStream` / `Command::new` /
`env::var` / `SystemTime::now` etc., propagates required caps through
the call graph to a fixpoint, and warns on `provide!`/`Confirm::grant`/
`Root::ambient` mint sites (`--strict-mint` makes them errors; mark
approval code `// typedcaps: allow-mint`). Escape hatch:
`// typedcaps: allow Fs` above a function — greppable, deliberate.
Alias resolution covers `use` trees (renames, grouped/plain leaf
imports, globs), same-file `macro_rules!` bodies propagate to
invocation sites, and compile-time reads (`include_str!`, `env!`)
count as capability use. `--seatbelt` adds strict minting plus a
`#![forbid(unsafe_code)]` crate-root requirement; `--json` emits
machine-readable diagnostics. On `main` (unreleased, not in
0.1.6) the checker also warns on declared-but-unexercised caps —
a `needs` declaration whose body never touches the cap directly
or via a callee. That warning and real bodies/callers for the
`agent_api` example stubs fix mutation-testing survivors
reported by Zdgsd (issue #3); `scripts/mutate-typedcaps.py` re-runs the
suite, and the post-fix run catches all 25 mutants (0 survivors).

**Seatbelt pack:** `seatbelt/clippy.toml` (clippy
disallowed-methods/types/macros for ambient `std` entry points —
HIR path resolution catches aliases lexical scanning cannot) +
`scripts/seatbelt.sh` running both layers as a CI gate
(`--self-test` proves both bite). Limits, honestly: neither layer
sees inside dependencies, proc-macros, `build.rs`, or FFI, and
the denylists must chase std growth. Seatbelt for cooperative
code, never a sandbox — see [seatbelt/README.md](seatbelt/README.md).

### 3. Refinement types

```rust
refinement!(Month, u8, |v| (1..=12).contains(v));
Month::check(13) // None
const fn percent_ok(v: &u8) -> bool { *v <= 100 }
refinement_const!(Percent, u8, percent_ok);
const FULL: Percent = Percent::new_const(100); // 101 = compile error
```

### 4. Property tests with shrinking

```rust
prop_test!(addition_commutes, 1000, |a: u16, b: u16| {
    (a as u32 + b as u32) == (b as u32 + a as u32)
});
```

Deterministic splitmix64 seeds; failure reports smallest failing seed
and shrunk input (greedy shrink; exact threshold found in tests).

### 5. Verify blocks (model checking)

```rust
let verdict = verify! {
    init: Airlock { inner: false, outer: false, interlock: true },
    actions: [
        "open_inner" => |s: &Airlock| (!s.inner && !s.outer)
            .then(|| Airlock { inner: true, ..*s }),
        // ...
    ],
    invariant: |s: &Airlock| !(s.inner && s.outer),
    bound: 100_000,
};
// Verdict::Proved { states: 3 } — or Counterexample with shortest path,
// or Unknown if the bound is exceeded (no false proof).
```

Explicit-state BFS. Proves the invariant on all states reachable via
declared atomic actions. Does not prove undeclared actions,
interleavings inside an action, liveness, or model/program fidelity.

### 6. Confirmation tokens + view aliases

`Confirm` is deliberately non-`Copy`: one user approval authorizes
exactly one destructive action (see `examples/agent_api.rs`).
`View<'a, T>`, `ViewStr<'a>` etc. hide `&` at call sites.

## Benchmarks vs Blood and plain Rust

Three-way, identical inputs/outputs, interleaved. Timings are
**mins** (not medians) from 2026-12-28 on a contended shared VM
(load avg ~8; medians were far higher — full min/median table,
methodology, and honest losses in
[BENCHMARKS.md](BENCHMARKS.md), "Update 2026-12-28 (later)"):

| workload | Blood 0.0.25 | plain Rust | Rust+typedcaps (fast helpers where noted) |
|---|---|---|---|
| search 50MB | 45.9ms | 83.2ms | **18.7ms** (fast, streaming) |
| tree walk 10k | 30.4ms | 23.8ms | **8.6ms** (fast, parallel) |
| JSON 100k | 15.9ms | 21.0ms | **10.6ms** (fast) |
| hash 100MB (FNV) | 286.7ms | 284.9ms | 287.5ms (typedcaps, no fast helper; tie) |
| binary, full bench (stripped) | **275KB** | 313KB | 352KB (opt-z; build settings differ, see BENCHMARKS.md) |

`typedcaps::fast` ships zero-dependency streaming substring search
(read+search in 1MiB chunks, never materializes the file - 2.5x
Blood here), AVX2/SWAR memchr, buffer-reuse JSON, parallel walk,
and a fast hash, gated behind the same capability tokens. (The
fast hash is a different hash from FNV, so it is not in the hash
row: 91.3ms min for the same 100MB, BENCHMARKS.md.) Blood
still wins binary size (smaller runtime than Rust std; in the
first 2026-12-28 run plain Rust and Rust+typedcaps were the same
359KB, i.e. typedcaps itself added ~0 there — a 282KB typedcaps
*hello* binary exists but is not comparable to the full bench
binaries above) and JSON ergonomics (one-line
derive vs specialized writer).

## Zero runtime cost

Tokens are ZSTs (`size_of == 0`, const-asserted). In the release bench
binary the token-taking and plain hash functions are identical-code
folded into one function — the token parameter is erased entirely.
Timing (`cargo run --release --example bench`, interleaved rounds):
median ratio caps/plain ≈ 0.91–1.03 across 2026-12-28 runs on a contended VM —
no measurable difference; the codegen identity is the real proof.

## Benchmark it yourself

Standard reproducible with/without comparison — search/walk/JSON/hash/
startup/binary, plain vs typedcaps vs fast, identical outputs verified,
interleaved rounds, settings matrix (threads/chunk/dataset), JSON+markdown
reports: see [BENCHMARKING.md](BENCHMARKING.md). Run it on your program
and report via the Benchmark results issue template.

## Checker tradeoff: why no syn/proc-macros

| Option | Pros | Cons |
|---|---|---|
| **Chosen: macro_rules + pure-std lexical checker + clippy pack** | Zero deps (Crabby audited-deps rule: nothing to audit/pin), offline, fast, simple; clippy adds HIR path resolution | Lexical layer blind to proc-macro expansions, trait dispatch, FFI, re-export chains; clippy layer blind inside dependencies; denylist rot |
| syn/quote/proc-macro2 attribute | Real AST, better spans, body rewriting | 3 deps to justify/pin/audit, proc-macro compile cost, still blind to cross-crate/trait dispatch without rustc internals |
| rustc driver / lint pass | True name resolution | Nightly-only, brittle, months of maintenance |

The lexical checker is a seatbelt for first-party code, not a sandbox
for untrusted code. If typedcaps ever needs to police untrusted code,
that is a rustc-driver project, not a macro project.

## Honest limits

- Crate-root tokens are `Copy` and escapable once granted (except
  `Confirm`); strict mode (`typedcaps::strict`) is the opt-in
  answer: unforgeable, branded, scoped, attenuable, revocable.
- `provide!` is available to any code: this structures authority, it
  does not sandbox. Mint-site warnings + `--strict-mint` keep grants
  visible and greppable. Strict mode confines minting to `unsafe`,
  but ambient safe `std` still bypasses tokens — the seatbelt
  (checker + clippy pack + `forbid(unsafe_code)` + dep/build
  audit) is load-bearing, and adversarial code needs an
  OS/WASM/process boundary. Never a sandbox.
- Refinements check at construction; arithmetic on `.get()` escapes.
- Property tests sample; verify blocks check finite models. Neither
  is a theorem prover.
- `needs!` syntax: caps before `-> Ret`, `fails [E]`, inline
  `HashMap<K, V>` arg types need an alias (macro_rules follow-sets).

## Run

```sh
cargo test --offline                 # lib + checker + strict + doctests
./check_compile_fail.sh              # 8 compile-fail proofs (incl. strict)
./scripts/seatbelt.sh --self-test    # checker + clippy pack both bite
cargo run --offline --example agent_api
cargo run --release --offline --example bench          # standard benchmark suite
cargo run --release --example bench -- --quick         # smoke run
cargo run --offline --bin typedcaps-check -- examples/agent_api.rs
```

License: MIT.

## Comparison

| | typedcaps | proptest | Kani | Flux |
|---|---|---|---|---|
| Capabilities/effects (`needs`/`fails`) | Yes | No | No | No |
| Refinement types | Yes | No | Partial | Yes (research checker) |
| Property tests + shrinking | Yes | Yes (mature) | No | No |
| Model checking | Finite explicit-state | No | Yes (heavy) | No |
| Dependencies | **Zero** | Several | External toolchain | rustc fork |

typedcaps does not replace the mature tools; it unifies the everyday
80% in one zero-dependency crate. Honest limits are documented above.

## Disclosure

typedcaps was developed with AI assistance, human-reviewed, and is
maintained as open source under the MIT license. Inspired by the
[Blood language](https://blood-lang.org)'s effects/verification ideas;
not affiliated with Anomaly or Blood.
