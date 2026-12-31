#!/usr/bin/env python3
"""Contract-mutation harness for typedcaps (rebuild).

The mutation harness Zdgsd ran for issue #1 (and re-filed survivors as
issue #3) was lost with the scratch dir; this is a faithful rebuild of
the same method. For every cap declaration in the examples it generates
mutants that drop, swap, or unwrap the declaration, then runs both
enforcement layers independently and records, per mutant, which layer(s)
caught it:

    1. Type layer:    cargo check --example <name>   (rustc; tokens in
                      signatures, call sites, bounds)
    2. Checker layer: typedcaps-check <file> --json   (lexical pass;
                      forbidden std paths, aliases, macro bodies,
                      transitive callee requirements, unexercised caps)

Verdicts: CAUGHT-BOTH, CAUGHT-TYPE (type layer alone), CAUGHT-CHECKER
(checker alone), SURVIVED (neither). Two indirection probes (S13 alias,
S14 macro) are kept separate: the type layer accepts them by design, and
the question is whether the checker resolves the indirection.

count.rs declares no caps, so it is a negative control (0 mutants) and
its baseline checker diagnostic (main uses Env) is recorded.

Semantic choices made in this rebuild (the original script is lost, so
these are decisions, not transcriptions):

  * "caught" at the type layer means any rustc error, including a macro
    arm mismatch with no E-code (recorded as "structural"): e.g. dropping
    the only cap from a needs! block leaves no matching arm.
  * "caught" at the checker layer means the mutant produces at least one
    diagnostic message that the baseline (unmutated) run of the same file
    does not. Messages are compared by text, not line number, because
    mutations shift lines.
  * unwrap mutants keep the macro's expansion minus the token parameter
    (the fails clause becomes a plain Result return). The only delta vs
    the original is the removed token parameter, so the arity mismatch
    at the call site (E0061) is what the type layer sees, not a parse
    error from the leftover `fails` keyword.
  * probes append a fresh function (plus a re-export module or a
    macro_rules!) instead of mutating an existing declaration: the
    indirection must be reachable from an undeclared caller to be
    visible to the checker.
  * the harness mutates examples in place and restores them at the end,
    matching the original `cargo check --example` workflow.
  * the original per-mutant verdicts (issue #1 table, pre-c64075c) are
    embedded as ORIGINAL_VERDICTS so the results JSON carries a
    per-mutant delta against the published run.

Usage:
    python3 scripts/mutate-typedcaps.py            # writes scripts/mutation-results.json
    python3 scripts/mutate-typedcaps.py --json /tmp/out.json

Requires cargo and a built target/debug/typedcaps-check (built
automatically if missing). Stdlib only.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CHECK_BIN = os.path.join(REPO, "target", "debug", "typedcaps-check")

EXAMPLES = ("agent_api", "count", "strict_caps")

# Per-mutant verdicts from the original run (issue #1 table, before the
# c64075c fix). Kept so the results JSON carries the delta.
ORIGINAL_VERDICTS = {
    "A1": "CAUGHT-BOTH", "A2": "CAUGHT-BOTH", "A9": "CAUGHT-BOTH",
    "A10": "CAUGHT-COMPILE", "A11": "CAUGHT-COMPILE", "A4": "CAUGHT-COMPILE",
    "A7": "CAUGHT-COMPILE",
    "S1": "CAUGHT-COMPILE", "S2": "CAUGHT-COMPILE", "S3": "CAUGHT-BOTH",
    "S4": "CAUGHT-COMPILE", "S5": "CAUGHT-COMPILE", "S6": "CAUGHT-BOTH",
    "S7": "CAUGHT-COMPILE", "S8": "CAUGHT-COMPILE", "S9": "CAUGHT-COMPILE",
    "S10": "CAUGHT-COMPILE", "S11": "CAUGHT-COMPILE", "S12": "CAUGHT-COMPILE",
    "A3": "SURVIVED", "A5": "SURVIVED", "A6": "SURVIVED", "A8": "SURVIVED",
    "S13": "CHECKER-RESOLVES-ALIAS", "S14": "CHECKER-RESOLVES-MACRO",
}


def sub1(src, old, new):
    """Replace exactly one occurrence; fail loudly otherwise."""
    n = src.count(old)
    if n != 1:
        raise AssertionError(f"expected 1 occurrence of {old!r}, found {n}")
    return src.replace(old, new)


def unwrap_needs_block(src, fn):
    """Unwrap a needs! { fn ... } block down to the macro's expansion
    minus the token parameter: `needs Cap fails [E] -> R` becomes a plain
    `-> Result<R, E>` return. The caller then passes one argument too
    many (E0061), which is the arity signal the type layer should see."""
    pat = re.compile(
        r"needs! \{\n(    fn " + re.escape(fn) + r"\(.*?\n    \})\n\}\n",
        re.S,
    )
    m = pat.search(src)
    if not m:
        raise AssertionError(f"needs! block for {fn} not found")
    block = m.group(1)
    sig = re.compile(
        r"^(    fn \w+\([^)]*\) )needs \w+ fails \[([^\]]+)\] -> ([^ ]+) \{$",
        re.M,
    )
    sm = sig.search(block)
    if not sm:
        raise AssertionError(f"needs! signature not found in {fn} block")
    block = sig.sub(
        lambda mm: mm.group(1) + "-> Result<" + mm.group(3) + ", " + mm.group(2) + "> {",
        block,
        count=1,
    )
    return src[: m.start()] + block + "\n" + src[m.end() :]


PROBE_ALIAS = """
// --- harness probe S13: capability use routed through a re-export
// alias. The type layer accepts by design (no tokens in the signature);
// the question is whether the checker resolves `reexport::fs` back to
// std::fs.
#[allow(dead_code)]
mod reexport {
    pub use std::fs as fs;
}

#[allow(dead_code)]
fn alias_probe(path: &str) -> String {
    reexport::fs::read_to_string(path).unwrap_or_default()
}
"""

PROBE_MACRO = """
// --- harness probe S14: capability use inside a same-file macro_rules
// body. The type layer accepts by design; the question is whether the
// checker propagates the macro's Fs requirement to the invocation site.
macro_rules! read_it {
    ($p:expr) => {
        std::fs::read_to_string($p).unwrap_or_default()
    };
}

#[allow(dead_code)]
fn macro_probe(path: &str) -> String {
    read_it!(path)
}
"""


def mutants_agent_api(src):
    return [
        ("A1", "Fs", "swap Fs -> Clock (agent_read_file)", "cap-mutant", None,
         sub1(src, "fn agent_read_file(path: &str) needs Fs fails",
                 "fn agent_read_file(path: &str) needs Clock fails")),
        ("A2", "Fs", "drop (agent_read_file)", "cap-mutant", None,
         sub1(src, "fn agent_read_file(path: &str) needs Fs fails",
                 "fn agent_read_file(path: &str) fails")),
        ("A3", "Net", "swap Net -> Fs (agent_fetch)", "cap-mutant", None,
         sub1(src, "fn agent_fetch(host: &str) needs Net fails",
                 "fn agent_fetch(host: &str) needs Fs fails")),
        ("A4", "Net", "drop (agent_fetch)", "cap-mutant", None,
         sub1(src, "fn agent_fetch(host: &str) needs Net fails",
                 "fn agent_fetch(host: &str) fails")),
        ("A5", "Net", "unwrap needs! block (agent_fetch)", "cap-mutant", None,
         unwrap_needs_block(src, "agent_fetch")),
        ("A6", "Exec", "swap Exec -> Net (agent_run)", "cap-mutant", None,
         sub1(src, "fn agent_run(cmd: &str) needs Exec fails",
                 "fn agent_run(cmd: &str) needs Net fails")),
        ("A7", "Exec", "drop (agent_run)", "cap-mutant", None,
         sub1(src, "fn agent_run(cmd: &str) needs Exec fails",
                 "fn agent_run(cmd: &str) fails")),
        ("A8", "Exec", "unwrap needs! block (agent_run)", "cap-mutant", None,
         unwrap_needs_block(src, "agent_run")),
        ("A9", "Fs", "swap Fs -> Clock (agent_delete)", "cap-mutant", None,
         sub1(src, "fn agent_delete(path: &str, _fs: Fs, confirm: Confirm)",
                 "fn agent_delete(path: &str, _fs: Clock, confirm: Confirm)")),
        ("A10", "Fs", "drop _fs parameter (agent_delete)", "cap-mutant", None,
         sub1(src, "fn agent_delete(path: &str, _fs: Fs, confirm: Confirm)",
                 "fn agent_delete(path: &str, confirm: Confirm)")),
        ("A11", "Confirm", "swap Confirm -> Fs (agent_delete)", "cap-mutant", None,
         sub1(src, "fn agent_delete(path: &str, _fs: Fs, confirm: Confirm)",
                 "fn agent_delete(path: &str, _fs: Fs, confirm: Fs)")),
    ]


def mutants_strict_caps(src):
    return [
        ("S1", "Fs", "drop bound (load)", "cap-mutant", None,
         sub1(src, "fn load<'b, C: Needs<Fs<'b>>>(ctx: &C)",
                 "fn load<'b, C>(ctx: &C)")),
        ("S2", "Fs", "swap Fs -> Clock (load)", "cap-mutant", None,
         sub1(src, "fn load<'b, C: Needs<Fs<'b>>>(ctx: &C)",
                 "fn load<'b, C: Needs<Clock<'b>>>(ctx: &C)")),
        ("S3", "Fs", "drop Needs<Fs> bound (report)", "cap-mutant", None,
         sub1(src, "    C: Needs<Fs<'b>> + Needs<Clock<'b>> + Needs<Env<'b>>,",
                 "    C: Needs<Clock<'b>> + Needs<Env<'b>>,")),
        ("S4", "Clock", "drop Needs<Clock> bound (report)", "cap-mutant", None,
         sub1(src, "    C: Needs<Fs<'b>> + Needs<Clock<'b>> + Needs<Env<'b>>,",
                 "    C: Needs<Fs<'b>> + Needs<Env<'b>>,")),
        ("S5", "Env", "drop Needs<Env> bound (report)", "cap-mutant", None,
         sub1(src, "    C: Needs<Fs<'b>> + Needs<Clock<'b>> + Needs<Env<'b>>,",
                 "    C: Needs<Fs<'b>> + Needs<Clock<'b>>,")),
        ("S6", "Fs", "swap Fs -> Host (report)", "cap-mutant", None,
         sub1(src, "    C: Needs<Fs<'b>> + Needs<Clock<'b>> + Needs<Env<'b>>,",
                 "    C: Needs<Host<'b>> + Needs<Clock<'b>> + Needs<Env<'b>>,")),
        ("S7", "Fs", "drop (load_trimmed strict_needs)", "cap-mutant", None,
         sub1(src, "pub fn load_trimmed(path: &str) needs (fs: Fs) as ctx",
                 "pub fn load_trimmed(path: &str) needs () as ctx")),
        ("S8", "Fs", "swap Fs -> Clock (load_trimmed)", "cap-mutant", None,
         sub1(src, "pub fn load_trimmed(path: &str) needs (fs: Fs)",
                 "pub fn load_trimmed(path: &str) needs (fs: Clock)")),
        ("S9", "Fs", "swap Fs -> Clock (load_async)", "cap-mutant", None,
         sub1(src, "async fn load_async(path: &str) needs (fs: Fs)",
                 "async fn load_async(path: &str) needs (fs: Clock)")),
        ("S10", "Fs", "drop .grant_fs (main)", "cap-mutant", None,
         sub1(src, "        .builder()\n        .grant_fs(&dir)\n",
                 "        .builder()\n")),
        ("S11", "Clock", "drop .grant_clock (main)", "cap-mutant", None,
         sub1(src, "        .grant_fs(&dir)\n        .grant_clock()\n",
                 "        .grant_fs(&dir)\n")),
        ("S12", "Env", "drop .grant_env (main)", "cap-mutant", None,
         sub1(src, '        .grant_clock()\n        .grant_env(&["HOME"]);\n',
                 "        .grant_clock();\n")),
        ("S13", "Fs", "alias probe: reexport::fs::read_to_string", "probe", "alias",
         src + PROBE_ALIAS),
        ("S14", "Fs", "macro probe: read_it! macro body", "probe", "macro",
         src + PROBE_MACRO),
    ]


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)


def type_layer(example):
    """Layer 1: rustc. Caught = any error, including macro arm mismatch."""
    r = run(["cargo", "check", "--example", example])
    if r.returncode == 0:
        return {"caught": False, "detail": "accepts"}
    err = r.stderr
    m = re.search(r"error\[(E\d+)\]", err)
    if m:
        first = next(
            (ln.strip() for ln in err.splitlines()
             if ln.startswith("error[" + m.group(1) + "]")),
            "",
        )
        return {"caught": True, "detail": first[:140]}
    if "no rules matched" in err:
        return {"caught": True, "detail": "structural (macro arm mismatch)"}
    lines = [ln for ln in err.splitlines() if ln.strip()]
    return {"caught": True, "detail": (lines[0][:140] if lines else "error")}


def checker_layer(example, baseline_msgs):
    """Layer 2: typedcaps-check. Caught = any diagnostic message not in
    the baseline run of the same (unmutated) file."""
    r = run([CHECK_BIN, os.path.join("examples", example + ".rs"), "--json"])
    if r.returncode not in (0, 1):
        raise AssertionError(f"typedcaps-check failed for {example}: {r.stderr[:200]}")
    d = json.loads(r.stdout)
    msgs = [x["message"] for x in d.get("diagnostics", [])]
    new = [m for m in msgs if m not in baseline_msgs]
    return {"caught": len(new) > 0, "new_diagnostics": new, "diagnostics": len(msgs)}


def verdict_of(kind, t_caught, c_caught):
    if kind == "probe":
        return "PROBE-RESOLVED" if c_caught else "PROBE-BLIND-SPOT"
    if t_caught and c_caught:
        return "CAUGHT-BOTH"
    if t_caught:
        return "CAUGHT-TYPE"
    if c_caught:
        return "CAUGHT-CHECKER"
    return "SURVIVED"


def layer_tuple(v):
    """Normalize a verdict to (type_caught, checker_caught) for deltas."""
    return {
        "CAUGHT-BOTH": (True, True),
        "CAUGHT-TYPE": (True, False),
        "CAUGHT-COMPILE": (True, False),  # original vocabulary
        "CAUGHT-CHECKER": (False, True),
        "CHECKER-RESOLVES-ALIAS": (False, True),
        "CHECKER-RESOLVES-MACRO": (False, True),
        "PROBE-RESOLVED": (False, True),
        "SURVIVED": (False, False),
        "PROBE-BLIND-SPOT": (False, False),
    }[v]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", default=os.path.join(HERE, "mutation-results.json"),
                    help="results JSON path (default: scripts/mutation-results.json)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if not os.path.exists(CHECK_BIN):
        print("building typedcaps-check ...", file=sys.stderr)
        r = run(["cargo", "build", "--bin", "typedcaps-check"])
        if r.returncode != 0:
            sys.exit("cargo build --bin typedcaps-check failed:\n" + r.stderr)

    # ---- run metadata
    sha = run(["git", "rev-parse", "HEAD"]).stdout.strip()
    rustc = run(["rustc", "--version"]).stdout.strip()
    cargo = run(["cargo", "--version"]).stdout.strip()
    toml = open(os.path.join(REPO, "Cargo.toml")).read()
    version = re.search(r'^version = "([^"]+)"', toml, re.M).group(1)

    # ---- baselines (unmutated files, both layers)
    originals = {}
    baselines = {}
    for ex in EXAMPLES:
        path = os.path.join(REPO, "examples", ex + ".rs")
        originals[ex] = open(path).read()
        t = type_layer(ex)
        c = checker_layer(ex, [])  # baseline: every diagnostic is "new" vs empty
        baselines[ex] = {
            "type": t["detail"],
            "checker_messages": c["new_diagnostics"],
        }
        baseline_msgs = set(baselines[ex]["checker_messages"])
        # store for mutant comparison
        baselines[ex]["_msgs"] = baseline_msgs

    # ---- mutants
    all_mutants = []
    for ex in EXAMPLES:
        src = originals[ex]
        if ex == "agent_api":
            all_mutants += mutants_agent_api(src)
        elif ex == "strict_caps":
            all_mutants += mutants_strict_caps(src)
        # count.rs: negative control, no cap declarations to mutate

    records = []
    for mid, cap, desc, kind, probe, mutated in all_mutants:
        ex = "agent_api" if mid.startswith("A") else "strict_caps"
        path = os.path.join(REPO, "examples", ex + ".rs")
        try:
            with open(path, "w") as f:
                f.write(mutated)
            t = type_layer(ex)
            c = checker_layer(ex, baselines[ex]["_msgs"])
        finally:
            with open(path, "w") as f:
                f.write(originals[ex])
        v = verdict_of(kind, t["caught"], c["caught"])
        orig = ORIGINAL_VERDICTS[mid]
        rec = {
            "id": mid,
            "example": ex,
            "cap": cap,
            "mutation": desc,
            "kind": kind,
            "type_layer": t,
            "checker_layer": {
                "caught": c["caught"],
                "new_diagnostics": c["new_diagnostics"],
            },
            "verdict": v,
            "original_verdict": orig,
            "changed_since_original": layer_tuple(v) != layer_tuple(orig),
        }
        if probe:
            rec["probe"] = probe
            rec["resolution"] = ("checker resolves the indirection"
                                 if v == "PROBE-RESOLVED" else "blind spot")
        records.append(rec)
        if not args.quiet:
            flag = " *CHANGED*" if rec["changed_since_original"] else ""
            print(f"  {mid:4s} {v:16s} type={'Y' if t['caught'] else 'n'} "
                  f"checker={'Y' if c['caught'] else 'n'}{flag}")

    # ---- summary
    verdicts = [r["verdict"] for r in records]
    both = verdicts.count("CAUGHT-BOTH")
    type_alone = verdicts.count("CAUGHT-TYPE")
    checker_alone = verdicts.count("CAUGHT-CHECKER")
    survived = verdicts.count("SURVIVED")
    type_caught = both + type_alone
    checker_caught = both + checker_alone
    summary = {
        "total": len(records),
        "caught_by_type_layer": type_caught,
        "caught_by_checker_layer": checker_caught,
        "caught_by_both": both,
        "caught_by_type_alone": type_alone,
        "caught_by_checker_alone": checker_alone,
        "survived": survived,
        "survivor_ids": [r["id"] for r in records if r["verdict"] == "SURVIVED"],
        "probes": {
            r["id"]: {"probe": r["probe"], "resolution": r["resolution"]}
            for r in records if r["kind"] == "probe"
        },
        "negative_control": (
            "count.rs declares no caps: 0 mutants generated; its baseline "
            "checker run flags main's Env use, recorded under baselines"
        ),
    }

    changed = [
        {"id": r["id"], "from": r["original_verdict"], "to": r["verdict"]}
        for r in records if r["changed_since_original"]
    ]

    out = {
        "harness": "scripts/mutate-typedcaps.py",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run": {
            "git_sha": sha,
            "rustc": rustc,
            "cargo": cargo,
            "typedcaps_version": version,
            "type_layer": "cargo check --example <name>",
            "checker_layer": "target/debug/typedcaps-check <file> --json",
        },
        "original_run": {
            "source": "issue #1 harness table (Zdgsd), pre-c64075c",
            "total": 25,
            "caught_by_type_layer": 19,
            "survivors": ["A3", "A5", "A6", "A8"],
            "probes": {"S13": "resolved via alias", "S14": "resolved via macro"},
        },
        "baselines": {
            ex: {"type": baselines[ex]["type"],
                 "checker_messages": baselines[ex]["checker_messages"]}
            for ex in EXAMPLES
        },
        "mutants": records,
        "summary": summary,
        "comparison": {"changed_since_original": changed},
    }

    with open(args.json, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")

    if not args.quiet:
        print()
        print(json.dumps(summary, indent=2))
        print(f"\nchanged since original run: "
              f"{', '.join(c['id'] + ' ' + c['from'] + ' -> ' + c['to'] for c in changed) or 'none'}")
        print(f"results written to {args.json}")


if __name__ == "__main__":
    main()
