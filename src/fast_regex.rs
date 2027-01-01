//! General regular expressions: Thompson NFA compiled to a Pike VM.
//!
//! Linear time in the haystack length for every pattern (no
//! backtracking, so no catastrophic cases), leftmost-first match
//! semantics, byte-oriented. Supported: literals, `.` (any byte
//! except `\n`), classes `[a-z]` / `[^...]` with ranges and escapes,
//! `\d \w \s \D \W \S`, anchors `^ $ \A \z \b \B` (`^`/`$` are text anchors; no multiline flag), quantifiers
//! `* + ? {n} {n,} {n,m}` greedy and lazy (`*?` etc.), alternation
//! `|`, groups `(...)` and `(?:...)`, lookahead `(?=...)` /
//! `(?!...)`, bounded-width lookbehind `(?<=...)` / `(?<!...)`
//! (the inner pattern must have a finite maximum length, at most
//! 1024 bytes; unbounded forms like `(?<=a+)` are a compile
//! error), escapes of punctuation plus `\n \r \t`, and a
//! bounded backreference subset: numbered `\1`-`\9`, named
//! groups `(?P<name>...)` / `(?<name>...)` referenced as
//! `\k<name>` or `(?P=name)`. A backreference matches the exact
//! bytes its group most recently captured (case-sensitive); a
//! group that did not participate fails the backreference. The
//! referenced group must be closed before the reference (no
//! forward or self references), and backreferences may not
//! appear inside lookaround nor reference a group defined
//! inside lookaround. Not supported: unbounded lookbehind,
//! Unicode classes/properties, flags, capture extraction
//! (groups structure the pattern and feed backreferences only;
//! there is no API to read captured spans).
//!
//! Search strategy, fastest first: literal alternations use the
//! crate's Teddy multi-literal scan; a required literal prefix (or
//! a required literal at a bounded offset) locates candidate
//! starts with memchr-anchored literal search; a rare first-byte
//! set locates candidates with a nibble-table scan. SIMD width
//! follows the target: AVX2/AVX-512 on x86_64, 16-byte
//! wasm `simd128` / aarch64 NEON kernels elsewhere, SWAR
//! streaming scans as the scalar fallback. Anchored
//! attempts and general scans run a lazy DFA (subset construction
//! over priority-ordered thread lists, cached transitions,
//! assertion context in the transition key), which preserves
//! leftmost-first semantics exactly, including alternation and
//! lazy quantifiers. The Pike VM remains the fallback when the
//! DFA is not applicable (too many byte classes / states).
//! Patterns containing a backreference cannot run on the
//! DFA/Pike/plan engines (the match depends on captured bytes),
//! so they run a backtracking matcher over the AST instead,
//! with the same literal/first-byte prefilters locating
//! candidate starts. Backtracking is inherently exponential
//! on shapes like `(a+)+\\1`, so it is explicitly bounded:
//! each anchored attempt has a step budget
//! (`100_000 + 16 * remaining haystack bytes`) and a recursion
//! depth cap; exceeding either fails that attempt (treated as
//! no match at that start) rather than hanging. That can miss
//! a match an unbounded engine would eventually find — the
//! same trade fancy-regex makes with its backtrack limit,
//! except this API has no error channel, so the attempt simply
//! fails. Patterns without backreferences keep the linear-time
//! guarantee above.
//!
//! Lookaround is a zero-width assertion evaluated by an anchored
//! sub-match (the inner pattern is itself a compiled `Regex`, so
//! lookaround nests): lookahead at the current position,
//! lookbehind ending exactly at the current position, trying
//! every start in its bounded width range (a fixed-width
//! lookbehind tries exactly one start). Patterns containing
//! lookaround skip the DFA and run the anchored plan / Pike VM,
//! with the literal and first-byte prefilters still applied — a
//! literal inside a positive lookbehind is a required literal at
//! a negative offset, so `(?<=status=)\d+` takes candidates
//! from `status=` occurrences. Inner anchors (`^`, `$`, `\b`)
//! see the full haystack and position. Cost note: each position
//! a thread reaches a lookaround pays an anchored sub-match, so
//! shapes like `(?=.*x)` attempted at every position are
//! quadratic in the worst case — the same shape is quadratic in
//! backtracking engines too; literal-led lookarounds
//! (`ERROR(?= status=5)`, `(?<=status=)\d+`) stay
//! prefilter-cheap.
//!
//! ```
//! let re = typedcaps::fast::Regex::new(r"status=\d+").unwrap();
//! assert!(re.is_match(b"GET /x status=200 ok"));
//! assert_eq!(re.find(b"a status=404 b"), Some((2, 12)));
//! assert_eq!(re.count(b"status=200 status=404"), 2);
//! ```

use std::fmt;

/// Compile error: message plus byte offset in the pattern.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegexError {
    pub message: &'static str,
    pub offset: usize,
}

impl fmt::Display for RegexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "regex error at {}: {}", self.offset, self.message)
    }
}
impl std::error::Error for RegexError {}

type Class = [u64; 4];

fn class_set(c: &mut Class, b: u8) {
    c[(b >> 6) as usize] |= 1u64 << (b & 63);
}
fn class_has(c: &Class, b: u8) -> bool {
    c[(b >> 6) as usize] >> (b & 63) & 1 == 1
}
fn class_single(b: u8) -> Class {
    let mut c = [0; 4];
    class_set(&mut c, b);
    c
}
fn class_range(lo: u8, hi: u8) -> Class {
    let mut c = [0; 4];
    for b in lo..=hi {
        class_set(&mut c, b);
    }
    c
}
fn class_union(a: &mut Class, b: &Class) {
    for (x, y) in a.iter_mut().zip(b) {
        *x |= y;
    }
}
fn class_negate(c: &mut Class) {
    for x in c.iter_mut() {
        *x = !*x;
    }
}
fn class_is_single(c: &Class) -> Option<u8> {
    let mut found = None;
    for (i, &w) in c.iter().enumerate() {
        if w != 0 {
            if w & (w - 1) != 0 || found.is_some() {
                return None;
            }
            found = Some((i as u8) * 64 + w.trailing_zeros() as u8);
        }
    }
    found
}

fn digit_class() -> Class {
    class_range(b'0', b'9')
}
fn word_class() -> Class {
    let mut c = class_range(b'a', b'z');
    class_union(&mut c, &class_range(b'A', b'Z'));
    class_union(&mut c, &digit_class());
    class_set(&mut c, b'_');
    c
}
fn space_class() -> Class {
    let mut c = [0; 4];
    for b in [b' ', b'\t', b'\n', b'\r', 0x0b, 0x0c] {
        class_set(&mut c, b);
    }
    c
}
fn dot_class() -> Class {
    let mut c = [!0; 4];
    c[0] &= !(1u64 << (b'\n' & 63));
    c
}
fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

#[derive(Debug, Clone)]
enum Ast {
    Empty,
    Class(Class),
    Assert(Assert),
    Look {
        node: Box<Ast>,
        positive: bool,
        kind: LookKind,
    },
    Concat(Vec<Ast>),
    Alt(Vec<Ast>),
    /// Capturing group, 1-based index in opening-paren order.
    /// Transparent to the NFA/plan engines; only the
    /// backreference matcher records its span.
    Capture {
        idx: usize,
        node: Box<Ast>,
    },
    /// Backreference to group `idx` (1-based): matches the
    /// exact bytes that group most recently captured.
    Backref(usize),
    Repeat {
        node: Box<Ast>,
        min: u32,
        max: Option<u32>,
        greedy: bool,
    },
}

/// Lookaround direction. `Behind(min, max)` is the bounded
/// width range of the inner pattern: it must match some
/// substring ending at the current position, of length in
/// `min..=max` (compile-time checked finite, max <= 1024).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LookKind {
    Ahead,
    Behind(usize, usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Assert {
    StartText,
    EndText,
    StartLine, // ^ : start of haystack (no multiline flag)
    EndLine,   // $ : end, or before a final \n
    WordB,
    NotWordB,
}

struct Parser<'a> {
    pat: &'a [u8],
    pos: usize,
    /// Capturing groups opened so far (next index is +1).
    groups: usize,
    /// Named groups: name bytes -> 1-based index.
    names: Vec<(Vec<u8>, usize)>,
    /// closed[i] once group i+1's closing paren is parsed;
    /// a backreference may only target a closed group.
    closed: Vec<bool>,
    /// in_look[i] when group i+1 was defined inside lookaround
    /// (its capture is not visible to backreferences).
    in_look: Vec<bool>,
    /// Current lookaround nesting depth.
    look_depth: usize,
}

impl<'a> Parser<'a> {
    fn new(pat: &'a [u8]) -> Self {
        Parser {
            pat,
            pos: 0,
            groups: 0,
            names: Vec::new(),
            closed: Vec::new(),
            in_look: Vec::new(),
            look_depth: 0,
        }
    }

    /// Open a capturing group; returns its 1-based index.
    fn open_group(&mut self) -> Result<usize, RegexError> {
        if self.groups >= 999 {
            return Err(self.err("too many capturing groups (max 999)"));
        }
        self.groups += 1;
        self.closed.push(false);
        self.in_look.push(self.look_depth > 0);
        Ok(self.groups)
    }

    /// Validate a backreference target and build the node.
    fn backref(&self, idx: usize) -> Result<Ast, RegexError> {
        if self.look_depth > 0 {
            return Err(self.err("backreference inside lookaround is not supported"));
        }
        if idx == 0 || idx > self.groups || !self.closed[idx - 1] {
            return Err(self.err(
                "backreference to an undefined or not-yet-closed group (no forward/self references)",
            ));
        }
        if self.in_look[idx - 1] {
            return Err(
                self.err("backreference to a group defined inside lookaround is not supported")
            );
        }
        Ok(Ast::Backref(idx))
    }

    /// Parse a group name up to `>`; `self.pos` is just past
    /// the `<`. Names: `[A-Za-z_][A-Za-z0-9_]*`.
    fn parse_group_name(&mut self) -> Result<Vec<u8>, RegexError> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b == b'>' {
                break;
            }
            if !(b.is_ascii_alphanumeric() || b == b'_') {
                return Err(self.err("invalid group name"));
            }
            self.pos += 1;
        }
        let name = &self.pat[start..self.pos];
        if name.is_empty()
            || !(name[0].is_ascii_alphabetic() || name[0] == b'_')
            || self.bump() != Some(b'>')
        {
            return Err(self.err("invalid group name"));
        }
        Ok(name.to_vec())
    }
}

impl<'a> Parser<'a> {
    fn err(&self, message: &'static str) -> RegexError {
        RegexError {
            message,
            offset: self.pos,
        }
    }
    fn peek(&self) -> Option<u8> {
        self.pat.get(self.pos).copied()
    }
    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn parse_alt(&mut self) -> Result<Ast, RegexError> {
        let mut alts = vec![self.parse_concat()?];
        while self.peek() == Some(b'|') {
            self.pos += 1;
            alts.push(self.parse_concat()?);
        }
        if alts.len() == 1 {
            Ok(alts.pop().unwrap())
        } else {
            Ok(Ast::Alt(alts))
        }
    }

    fn parse_concat(&mut self) -> Result<Ast, RegexError> {
        let mut items = Vec::new();
        while let Some(b) = self.peek() {
            if b == b'|' || b == b')' {
                break;
            }
            items.push(self.parse_repeat()?);
        }
        match items.len() {
            0 => Ok(Ast::Empty),
            1 => Ok(items.pop().unwrap()),
            _ => Ok(Ast::Concat(items)),
        }
    }

    fn parse_repeat(&mut self) -> Result<Ast, RegexError> {
        let atom = self.parse_atom()?;
        let (min, max) = match self.peek() {
            Some(b'*') => {
                self.pos += 1;
                (0, None)
            }
            Some(b'+') => {
                self.pos += 1;
                (1, None)
            }
            Some(b'?') => {
                self.pos += 1;
                (0, Some(1))
            }
            Some(b'{') => match self.try_parse_braces()? {
                Some(mm) => mm,
                None => return Ok(atom), // literal '{' handled as atom next round? no: treat as literal below
            },
            _ => return Ok(atom),
        };
        if matches!(atom, Ast::Assert(_) | Ast::Look { .. }) {
            return Err(self.err("quantifier cannot follow an assertion"));
        }
        let greedy = if self.peek() == Some(b'?') {
            self.pos += 1;
            false
        } else {
            true
        };
        // Reject stacked quantifiers like a** (regex crate errors too).
        if matches!(self.peek(), Some(b'*' | b'+' | b'?')) {
            return Err(self.err("quantifier cannot follow a quantifier"));
        }
        Ok(Ast::Repeat {
            node: Box::new(atom),
            min,
            max,
            greedy,
        })
    }

    /// `{n}`, `{n,}`, `{n,m}`; Ok(None) if not a valid brace form
    /// (then `{` is a literal, matching common regex behaviour).
    fn try_parse_braces(&mut self) -> Result<Option<(u32, Option<u32>)>, RegexError> {
        let save = self.pos;
        self.pos += 1; // {
        let read_num = |p: &mut Self| -> Option<u32> {
            let start = p.pos;
            let mut v: u64 = 0;
            while let Some(b) = p.peek() {
                if !b.is_ascii_digit() {
                    break;
                }
                v = v * 10 + (b - b'0') as u64;
                if v > 100_000 {
                    return None;
                }
                p.pos += 1;
            }
            if p.pos == start {
                None
            } else {
                Some(v as u32)
            }
        };
        let min = match read_num(self) {
            Some(v) => v,
            None => {
                self.pos = save;
                return Ok(None);
            }
        };
        let max = match self.bump() {
            Some(b'}') => Some(min),
            Some(b',') => {
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    None
                } else {
                    match read_num(self) {
                        Some(v) if self.bump() == Some(b'}') => Some(v),
                        _ => {
                            self.pos = save;
                            return Ok(None);
                        }
                    }
                }
            }
            _ => {
                self.pos = save;
                return Ok(None);
            }
        };
        if let Some(m) = max {
            if m < min {
                return Err(self.err("repetition range min exceeds max"));
            }
        }
        if min > 10_000 || max.is_some_and(|m| m > 10_000) {
            return Err(self.err("repetition count too large (max 10000)"));
        }
        Ok(Some((min, max)))
    }

    fn parse_atom(&mut self) -> Result<Ast, RegexError> {
        match self.bump() {
            None => Err(self.err("unexpected end of pattern")),
            Some(b'(') => {
                // (positive, behind)
                let mut look: Option<(bool, bool)> = None;
                // Capturing group index, when this is `(...)`,
                // `(?P<name>...)`, or `(?<name>...)`.
                let mut capture: Option<usize> = None;
                if self.peek() == Some(b'?') {
                    match self.pat.get(self.pos + 1) {
                        Some(b':') => self.pos += 2,
                        Some(b'=') => {
                            look = Some((true, false));
                            self.pos += 2;
                        }
                        Some(b'!') => {
                            look = Some((false, false));
                            self.pos += 2;
                        }
                        Some(b'P') => match self.pat.get(self.pos + 2) {
                            Some(b'<') => {
                                self.pos += 3;
                                let name = self.parse_group_name()?;
                                if self.names.iter().any(|(n, _)| *n == name) {
                                    return Err(self.err("duplicate group name"));
                                }
                                let idx = self.open_group()?;
                                self.names.push((name, idx));
                                capture = Some(idx);
                            }
                            Some(b'=') => {
                                // (?P=name) named backreference.
                                self.pos += 3;
                                let start = self.pos;
                                while self.peek().is_some_and(|b| b != b')') {
                                    self.pos += 1;
                                }
                                let name = self.pat[start..self.pos].to_vec();
                                if self.bump() != Some(b')') {
                                    return Err(self.err("unclosed named backreference"));
                                }
                                return match self.names.iter().find(|(n, _)| *n == name) {
                                    Some(&(_, idx)) => self.backref(idx),
                                    None => {
                                        Err(self.err("backreference to an undefined group name"))
                                    }
                                };
                            }
                            _ => {
                                return Err(self.err(
                                    "unsupported group syntax (only (?:...), (?=...), (?!...), (?<=...), (?<!...), (?P<name>...), (?<name>...), (?P=name))",
                                ));
                            }
                        },
                        Some(b'<') => match self.pat.get(self.pos + 2) {
                            Some(b'=') => {
                                look = Some((true, true));
                                self.pos += 3;
                            }
                            Some(b'!') => {
                                look = Some((false, true));
                                self.pos += 3;
                            }
                            _ => {
                                // (?<name>...) named capturing group.
                                self.pos += 2;
                                let name = self.parse_group_name()?;
                                if self.names.iter().any(|(n, _)| *n == name) {
                                    return Err(self.err("duplicate group name"));
                                }
                                let idx = self.open_group()?;
                                self.names.push((name, idx));
                                capture = Some(idx);
                            }
                        },
                        _ => {
                            return Err(self.err(
                                "unsupported group syntax (only (?:...), (?=...), (?!...), (?<=...), (?<!...), (?P<name>...), (?<name>...), (?P=name))",
                            ));
                        }
                    }
                } else {
                    capture = Some(self.open_group()?);
                }
                if look.is_some() {
                    self.look_depth += 1;
                }
                let inner = self.parse_alt();
                if look.is_some() {
                    self.look_depth -= 1;
                }
                let inner = inner?;
                if self.bump() != Some(b')') {
                    return Err(self.err("unclosed group"));
                }
                if let Some(idx) = capture {
                    self.closed[idx - 1] = true;
                    return Ok(Ast::Capture {
                        idx,
                        node: Box::new(inner),
                    });
                }
                match look {
                    Some((positive, behind)) => {
                        let kind = if behind {
                            let (min, max) = ast_len(&inner);
                            match max {
                                None => {
                                    return Err(self.err(
                                        "lookbehind must have bounded width (no unbounded quantifiers inside (?<=...) / (?<!...))",
                                    ));
                                }
                                Some(m) if m > 1024 => {
                                    return Err(
                                        self.err("lookbehind width too large (max 1024 bytes)")
                                    );
                                }
                                Some(m) => LookKind::Behind(min, m),
                            }
                        } else {
                            LookKind::Ahead
                        };
                        Ok(Ast::Look {
                            node: Box::new(inner),
                            positive,
                            kind,
                        })
                    }
                    None => Ok(inner),
                }
            }
            Some(b'[') => Ok(Ast::Class(self.parse_class()?)),
            Some(b'.') => Ok(Ast::Class(dot_class())),
            Some(b'^') => Ok(Ast::Assert(Assert::StartLine)),
            Some(b'$') => Ok(Ast::Assert(Assert::EndLine)),
            Some(b'\\') => self.parse_escape(),
            Some(b'*' | b'+' | b'?') => Err(self.err("quantifier without a preceding atom")),
            Some(b) => Ok(Ast::Class(class_single(b))),
        }
    }

    fn parse_escape(&mut self) -> Result<Ast, RegexError> {
        match self.bump() {
            None => Err(self.err("trailing backslash")),
            Some(b'd') => Ok(Ast::Class(digit_class())),
            Some(b'D') => Ok(Ast::Class(neg(digit_class()))),
            Some(b'w') => Ok(Ast::Class(word_class())),
            Some(b'W') => Ok(Ast::Class(neg(word_class()))),
            Some(b's') => Ok(Ast::Class(space_class())),
            Some(b'S') => Ok(Ast::Class(neg(space_class()))),
            Some(b'A') => Ok(Ast::Assert(Assert::StartText)),
            Some(b'z') => Ok(Ast::Assert(Assert::EndText)),
            Some(b'b') => Ok(Ast::Assert(Assert::WordB)),
            Some(b'B') => Ok(Ast::Assert(Assert::NotWordB)),
            Some(b @ b'1'..=b'9') => self.backref((b - b'0') as usize),
            Some(b'k') => {
                // \k<name> named backreference.
                if self.bump() != Some(b'<') {
                    return Err(self.err(r"expected \k<name> for a named backreference"));
                }
                let name = self.parse_group_name()?;
                match self.names.iter().find(|(n, _)| *n == name) {
                    Some(&(_, idx)) => self.backref(idx),
                    None => Err(self.err("backreference to an undefined group name")),
                }
            }
            Some(b'n') => Ok(Ast::Class(class_single(b'\n'))),
            Some(b'r') => Ok(Ast::Class(class_single(b'\r'))),
            Some(b't') => Ok(Ast::Class(class_single(b'\t'))),
            Some(b) if b.is_ascii_punctuation() || b == b' ' => Ok(Ast::Class(class_single(b))),
            Some(_) => Err(self.err("unsupported escape")),
        }
    }

    fn parse_class(&mut self) -> Result<Class, RegexError> {
        let mut negated = false;
        if self.peek() == Some(b'^') {
            negated = true;
            self.pos += 1;
        }
        let mut c: Class = [0; 4];
        let mut first = true;
        loop {
            let b = match self.peek() {
                None => return Err(self.err("unclosed character class")),
                Some(b']') if !first => {
                    self.pos += 1;
                    break;
                }
                Some(b) => b,
            };
            first = false;
            // Class escapes that expand to sets.
            if b == b'\\' {
                match self.pat.get(self.pos + 1).copied() {
                    Some(b'd') => {
                        self.pos += 2;
                        class_union(&mut c, &digit_class());
                        continue;
                    }
                    Some(b'w') => {
                        self.pos += 2;
                        class_union(&mut c, &word_class());
                        continue;
                    }
                    Some(b's') => {
                        self.pos += 2;
                        class_union(&mut c, &space_class());
                        continue;
                    }
                    Some(b'D') => {
                        self.pos += 2;
                        class_union(&mut c, &neg(digit_class()));
                        continue;
                    }
                    Some(b'W') => {
                        self.pos += 2;
                        class_union(&mut c, &neg(word_class()));
                        continue;
                    }
                    Some(b'S') => {
                        self.pos += 2;
                        class_union(&mut c, &neg(space_class()));
                        continue;
                    }
                    _ => {}
                }
            }
            let lo = self.class_char()?;
            // Range, unless '-' is last before ']'.
            if self.peek() == Some(b'-') && self.pat.get(self.pos + 1).is_some_and(|&n| n != b']') {
                self.pos += 1; // '-'
                let hi = self.class_char()?;
                if hi < lo {
                    return Err(self.err("character class range is reversed"));
                }
                class_union(&mut c, &class_range(lo, hi));
            } else {
                class_set(&mut c, lo);
            }
        }
        if negated {
            class_negate(&mut c);
        }
        Ok(c)
    }

    fn class_char(&mut self) -> Result<u8, RegexError> {
        match self.bump() {
            None => Err(self.err("unclosed character class")),
            Some(b'\\') => match self.bump() {
                Some(b'n') => Ok(b'\n'),
                Some(b'r') => Ok(b'\r'),
                Some(b't') => Ok(b'\t'),
                Some(b) if b.is_ascii_punctuation() || b == b' ' => Ok(b),
                _ => Err(self.err("unsupported escape in character class")),
            },
            Some(b) => Ok(b),
        }
    }
}

fn neg(mut c: Class) -> Class {
    class_negate(&mut c);
    c
}

// ---- NFA compilation -------------------------------------------------

#[derive(Debug, Clone)]
enum Inst {
    Class(Class, usize), // consume byte in class, go to pc
    Split(usize, usize), // prefer first
    Jmp(usize),
    Assert(Assert, usize),
    /// Zero-width lookaround: index into `Regex::looks`,
    /// polarity, direction/width, next pc. Thread proceeds iff
    /// the sub-regex lookaround test at the current position
    /// equals the polarity.
    Look(usize, bool, LookKind, usize),
    Match,
}

struct Compiler {
    prog: Vec<Inst>,
    looks: Vec<Regex>,
}

impl Compiler {
    fn emit(&mut self, inst: Inst) -> usize {
        self.prog.push(inst);
        self.prog.len() - 1
    }
    fn patch(&mut self, at: usize, to: usize) {
        match &mut self.prog[at] {
            Inst::Class(_, n) | Inst::Jmp(n) | Inst::Assert(_, n) | Inst::Look(_, _, _, n) => {
                *n = to
            }
            Inst::Split(a, b) => {
                if *a == usize::MAX {
                    *a = to;
                }
                if *b == usize::MAX {
                    *b = to;
                }
            }
            Inst::Match => {}
        }
    }
    /// Compile `ast`; returns (start pc, dangling outs to patch).
    fn compile(&mut self, ast: &Ast) -> Result<(usize, Vec<usize>), RegexError> {
        match ast {
            Ast::Empty => {
                let pc = self.emit(Inst::Jmp(usize::MAX));
                Ok((pc, vec![pc]))
            }
            Ast::Class(c) => {
                let pc = self.emit(Inst::Class(*c, usize::MAX));
                Ok((pc, vec![pc]))
            }
            Ast::Assert(a) => {
                let pc = self.emit(Inst::Assert(*a, usize::MAX));
                Ok((pc, vec![pc]))
            }
            Ast::Look {
                node,
                positive,
                kind,
            } => {
                let sub = Regex::from_ast((**node).clone())?;
                let idx = self.looks.len();
                self.looks.push(sub);
                let pc = self.emit(Inst::Look(idx, *positive, *kind, usize::MAX));
                Ok((pc, vec![pc]))
            }
            Ast::Concat(items) => {
                let mut start = None;
                let mut outs: Vec<usize> = Vec::new();
                for item in items {
                    let (s, o) = self.compile(item)?;
                    if start.is_none() {
                        start = Some(s);
                    }
                    for p in outs {
                        self.patch(p, s);
                    }
                    outs = o;
                }
                Ok((start.unwrap(), outs))
            }
            Ast::Alt(alts) => {
                let mut outs = Vec::new();
                let mut start = None;
                let mut prev_split: Option<usize> = None;
                for (i, alt) in alts.iter().enumerate() {
                    let (s, o) = self.compile(alt)?;
                    outs.extend(o);
                    if i == 0 {
                        start = Some(s);
                    }
                    if let Some(ps) = prev_split {
                        // second branch of previous split -> this alt
                        // (for >2 alts chain through a new split below)
                        if i + 1 < alts.len() {
                            let sp = self.emit(Inst::Split(s, usize::MAX));
                            if let Inst::Split(_, b) = &mut self.prog[ps] {
                                *b = sp;
                            }
                            prev_split = Some(sp);
                            continue;
                        } else if let Inst::Split(_, b) = &mut self.prog[ps] {
                            *b = s;
                        }
                    }
                    if i + 1 < alts.len() && prev_split.is_none() {
                        let sp = self.emit(Inst::Split(s, usize::MAX));
                        start = Some(sp);
                        prev_split = Some(sp);
                    }
                }
                Ok((start.unwrap(), outs))
            }
            Ast::Capture { node, .. } => self.compile(node),
            // Placeholder only: patterns with a backreference
            // run the backtracking matcher, never this program.
            // An empty class can never consume, so even a stray
            // path through here cannot produce a false match.
            Ast::Backref(_) => {
                let pc = self.emit(Inst::Class([0; 4], usize::MAX));
                Ok((pc, vec![pc]))
            }
            Ast::Repeat {
                node,
                min,
                max,
                greedy,
            } => self.compile_repeat(node, *min, *max, *greedy),
        }
    }

    fn compile_repeat(
        &mut self,
        node: &Ast,
        min: u32,
        max: Option<u32>,
        greedy: bool,
    ) -> Result<(usize, Vec<usize>), RegexError> {
        if self.prog.len() > 200_000 {
            return Err(RegexError {
                message: "compiled program too large",
                offset: 0,
            });
        }
        // Mandatory copies.
        let mut start: Option<usize> = None;
        let mut outs: Vec<usize> = Vec::new();
        for _ in 0..min {
            let (s, o) = self.compile(node)?;
            if start.is_none() {
                start = Some(s);
            }
            for p in outs {
                self.patch(p, s);
            }
            outs = o;
        }
        match max {
            None => {
                // Star over one more copy: split -> body -> split.
                let sp = self.emit(Inst::Split(usize::MAX, usize::MAX));
                let (s, o) = self.compile(node)?;
                for p in &o {
                    self.patch(*p, sp);
                }
                if greedy {
                    self.prog[sp] = Inst::Split(s, usize::MAX);
                } else {
                    self.prog[sp] = Inst::Split(usize::MAX, s);
                }
                match start {
                    None => Ok((sp, vec![sp])),
                    Some(st) => {
                        for p in outs {
                            self.patch(p, sp);
                        }
                        Ok((st, vec![sp]))
                    }
                }
            }
            Some(m) => {
                // (m-min) optional copies, each guarded by a split.
                // Outs accumulate: every split is also an exit.
                let mut exits: Vec<usize> = Vec::new();
                for _ in min..m {
                    let sp = self.emit(Inst::Split(usize::MAX, usize::MAX));
                    let (s, o) = self.compile(node)?;
                    if greedy {
                        self.prog[sp] = Inst::Split(s, usize::MAX);
                    } else {
                        self.prog[sp] = Inst::Split(usize::MAX, s);
                    }
                    exits.push(sp);
                    match start {
                        None => start = Some(sp),
                        Some(_) => {
                            for p in outs {
                                self.patch(p, sp);
                            }
                        }
                    }
                    outs = o;
                }
                exits.extend(outs);
                match start {
                    // min==max==0: matches empty.
                    None => {
                        let pc = self.emit(Inst::Jmp(usize::MAX));
                        Ok((pc, vec![pc]))
                    }
                    Some(st) => Ok((st, exits)),
                }
            }
        }
    }
}

fn patch_outs(prog: &mut [Inst], outs: &[usize], to: usize) {
    for &p in outs {
        match &mut prog[p] {
            Inst::Class(_, n) | Inst::Jmp(n) | Inst::Assert(_, n) | Inst::Look(_, _, _, n) => {
                *n = to
            }
            Inst::Split(a, b) => {
                if *a == usize::MAX {
                    *a = to;
                }
                if *b == usize::MAX {
                    *b = to;
                }
            }
            Inst::Match => {}
        }
    }
}

// ---- Required-literal analysis ---------------------------------------

/// Longest literal run that must appear in every match, plus whether
/// a literal run is a prefix of every match (with its byte length).
fn required_literals(ast: &Ast) -> (Vec<u8>, Vec<u8>) {
    fn literal_run(ast: &Ast, out: &mut Vec<u8>) -> bool {
        // Append literal bytes if ast is exactly literal; false if not.
        match ast {
            Ast::Class(c) => match class_is_single(c) {
                Some(b) => {
                    out.push(b);
                    true
                }
                None => false,
            },
            Ast::Concat(items) => {
                let save = out.len();
                for it in items {
                    if !literal_run(it, out) {
                        out.truncate(save);
                        return false;
                    }
                }
                true
            }
            Ast::Capture { node, .. } => literal_run(node, out),
            Ast::Repeat { node, min, max, .. } if *min >= 1 && *max == Some(*min) => {
                let mut one = Vec::new();
                if literal_run(node, &mut one) {
                    for _ in 0..*min {
                        out.extend_from_slice(&one);
                    }
                    true
                } else {
                    false
                }
            }
            Ast::Empty => true,
            _ => false,
        }
    }
    fn longest_required(ast: &Ast) -> Vec<u8> {
        match ast {
            Ast::Concat(items) => {
                let mut best: Vec<u8> = Vec::new();
                let mut run: Vec<u8> = Vec::new();
                for it in items {
                    let mut lit = Vec::new();
                    if let Ast::Repeat { node, min, max, .. } = it {
                        if *min >= 1 && *max != Some(*min) {
                            let mut one = Vec::new();
                            if literal_run(node, &mut one) {
                                for _ in 0..*min {
                                    run.extend_from_slice(&one);
                                }
                            }
                            if run.len() > best.len() {
                                best = std::mem::take(&mut run);
                            } else {
                                run.clear();
                            }
                            continue;
                        }
                    }
                    if literal_run(it, &mut lit) {
                        run.extend_from_slice(&lit);
                    } else {
                        if run.len() > best.len() {
                            best = std::mem::take(&mut run);
                        } else {
                            run.clear();
                        }
                        let inner = longest_required(it);
                        if inner.len() > best.len() {
                            best = inner;
                        }
                    }
                }
                if run.len() > best.len() {
                    best = run;
                }
                best
            }
            Ast::Capture { node, .. } => longest_required(node),
            Ast::Repeat { node, min, .. } if *min >= 1 => longest_required(node),
            Ast::Class(c) => class_is_single(c).map(|b| vec![b]).unwrap_or_default(),
            _ => Vec::new(),
        }
    }
    fn prefix_literal(ast: &Ast) -> Vec<u8> {
        match ast {
            Ast::Concat(items) => {
                let mut out = Vec::new();
                for it in items {
                    match it {
                        // Zero-width: a following literal is still
                        // the match prefix.
                        Ast::Assert(_) | Ast::Look { .. } => continue,
                        Ast::Repeat { node, min, .. } if *min >= 1 => {
                            let mut one = Vec::new();
                            if literal_run(node, &mut one) {
                                for _ in 0..*min {
                                    out.extend_from_slice(&one);
                                }
                            }
                            break;
                        }
                        _ => {
                            let mut lit = Vec::new();
                            if literal_run(it, &mut lit) {
                                out.extend_from_slice(&lit);
                            } else {
                                break;
                            }
                        }
                    }
                }
                out
            }
            _ => {
                let mut out = Vec::new();
                if literal_run(ast, &mut out) {
                    out
                } else {
                    Vec::new()
                }
            }
        }
    }
    (prefix_literal(ast), longest_required(ast))
}

fn anchored_at_start(ast: &Ast) -> bool {
    match ast {
        Ast::Assert(Assert::StartText | Assert::StartLine) => true,
        Ast::Concat(items) => items.first().is_some_and(anchored_at_start),
        Ast::Capture { node, .. } => anchored_at_start(node),
        _ => false,
    }
}

/// (min, max) consumed length; max None = unbounded.
fn ast_len(ast: &Ast) -> (usize, Option<usize>) {
    match ast {
        Ast::Empty | Ast::Assert(_) | Ast::Look { .. } => (0, Some(0)),
        Ast::Class(_) => (1, Some(1)),
        Ast::Capture { node, .. } => ast_len(node),
        // Captured length is data-dependent: min 0, unbounded.
        Ast::Backref(_) => (0, None),
        Ast::Concat(items) => {
            let mut min = 0usize;
            let mut max = Some(0usize);
            for it in items {
                let (a, b) = ast_len(it);
                min = min.saturating_add(a);
                max = match (max, b) {
                    (Some(x), Some(y)) => Some(x.saturating_add(y)),
                    _ => None,
                };
            }
            (min, max)
        }
        Ast::Alt(alts) => {
            let mut min = usize::MAX;
            let mut max = Some(0usize);
            for a in alts {
                let (x, y) = ast_len(a);
                min = min.min(x);
                max = match (max, y) {
                    (Some(m), Some(y)) => Some(m.max(y)),
                    _ => None,
                };
            }
            (min, max)
        }
        Ast::Repeat { node, min, max, .. } => {
            let (a, b) = ast_len(node);
            (
                a.saturating_mul(*min as usize),
                match (max, b) {
                    (Some(m), Some(b)) => Some(b.saturating_mul(*m as usize)),
                    (Some(0), _) => Some(0),
                    _ => None,
                },
            )
        }
    }
}

/// Possible first consumed bytes; None if the pattern can match
/// empty or the set is (nearly) all bytes.
fn first_set(ast: &Ast) -> Option<Class> {
    fn collect(ast: &Ast, out: &mut Class) -> bool {
        // Returns true if ast can match empty (continue past it).
        match ast {
            Ast::Empty | Ast::Assert(_) | Ast::Look { .. } => true,
            Ast::Class(c) => {
                class_union(out, c);
                false
            }
            Ast::Concat(items) => {
                for it in items {
                    if !collect(it, out) {
                        return false;
                    }
                }
                true
            }
            Ast::Alt(alts) => {
                let mut empty = false;
                for a in alts {
                    if collect(a, out) {
                        empty = true;
                    }
                }
                empty
            }
            Ast::Capture { node, .. } => collect(node, out),
            Ast::Backref(_) => {
                // First byte is whatever was captured: unknown,
                // and the capture may be empty.
                *out = [!0; 4];
                true
            }
            Ast::Repeat { node, min, .. } => {
                let inner_empty = collect(node, out);
                *min == 0 || inner_empty
            }
        }
    }
    let mut c: Class = [0; 4];
    if collect(ast, &mut c) {
        return None;
    }
    let bits: u32 = c.iter().map(|w| w.count_ones()).sum();
    if bits == 0 || bits > 200 {
        None
    } else {
        Some(c)
    }
}

/// Literal every match of `ast` ends with (possibly empty):
/// trailing literal run of a concat, common suffix of
/// alternation branches, last copy of a mandatory repeat.
/// Zero-width items are transparent.
fn suffix_literal(ast: &Ast) -> Vec<u8> {
    fn exact(ast: &Ast, out: &mut Vec<u8>) -> bool {
        match ast {
            Ast::Class(c) => match class_is_single(c) {
                Some(b) => {
                    out.push(b);
                    true
                }
                None => false,
            },
            Ast::Concat(items) => items.iter().all(|i| exact(i, out)),
            Ast::Capture { node, .. } => exact(node, out),
            Ast::Repeat { node, min, max, .. } if *max == Some(*min) => {
                let mut one = Vec::new();
                if exact(node, &mut one) {
                    for _ in 0..*min {
                        out.extend_from_slice(&one);
                    }
                    true
                } else {
                    false
                }
            }
            Ast::Empty => true,
            _ => false,
        }
    }
    match ast {
        Ast::Concat(items) => {
            let mut suffix: Vec<u8> = Vec::new();
            for it in items.iter().rev() {
                match it {
                    Ast::Assert(_) | Ast::Look { .. } | Ast::Empty => continue,
                    _ => {
                        let mut lit = Vec::new();
                        if exact(it, &mut lit) {
                            lit.extend_from_slice(&suffix);
                            suffix = lit;
                        } else {
                            let inner = suffix_literal(it);
                            let mut full = inner;
                            full.extend_from_slice(&suffix);
                            return full;
                        }
                    }
                }
            }
            suffix
        }
        Ast::Alt(alts) => {
            let mut common: Option<Vec<u8>> = None;
            for a in alts {
                let suf = suffix_literal(a);
                common = Some(match common {
                    None => suf,
                    Some(prev) => {
                        let mut n = 0;
                        while n < prev.len()
                            && n < suf.len()
                            && prev[prev.len() - 1 - n] == suf[suf.len() - 1 - n]
                        {
                            n += 1;
                        }
                        prev[prev.len() - n..].to_vec()
                    }
                });
                if common.as_ref().is_some_and(|c| c.is_empty()) {
                    break;
                }
            }
            common.unwrap_or_default()
        }
        Ast::Capture { node, .. } => suffix_literal(node),
        Ast::Repeat { node, min, .. } if *min >= 1 => {
            let mut lit = Vec::new();
            if exact(node, &mut lit) && !lit.is_empty() {
                let mut full = Vec::new();
                for _ in 0..*min {
                    full.extend_from_slice(&lit);
                }
                full
            } else {
                suffix_literal(node)
            }
        }
        Ast::Class(c) => class_is_single(c).map(|b| vec![b]).unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// Longest required literal with its (min, max) offset relative
/// to the match start (negative for a literal inside a positive
/// lookbehind, which sits before the match); max None =
/// unbounded offset.
fn required_literal_offset(ast: &Ast) -> (Vec<u8>, isize, Option<isize>) {
    fn exact_literal(ast: &Ast, out: &mut Vec<u8>) -> bool {
        match ast {
            Ast::Class(c) => match class_is_single(c) {
                Some(b) => {
                    out.push(b);
                    true
                }
                None => false,
            },
            Ast::Concat(items) => {
                let save = out.len();
                for it in items {
                    if !exact_literal(it, out) {
                        out.truncate(save);
                        return false;
                    }
                }
                true
            }
            Ast::Capture { node, .. } => exact_literal(node, out),
            Ast::Repeat { node, min, max, .. } if *max == Some(*min) => {
                let mut one = Vec::new();
                if exact_literal(node, &mut one) {
                    for _ in 0..*min {
                        out.extend_from_slice(&one);
                    }
                    true
                } else {
                    false
                }
            }
            Ast::Empty => true,
            _ => false,
        }
    }
    fn walk(
        ast: &Ast,
        min_off: isize,
        max_off: Option<isize>,
        best: &mut (Vec<u8>, isize, Option<isize>),
    ) {
        match ast {
            Ast::Concat(items) => {
                let (mut mn, mut mx) = (min_off, max_off);
                let mut run: Vec<u8> = Vec::new();
                let mut run_off = (mn, mx);
                for it in items {
                    let mut lit = Vec::new();
                    if exact_literal(it, &mut lit) && !lit.is_empty() {
                        if run.is_empty() {
                            run_off = (mn, mx);
                        }
                        run.extend_from_slice(&lit);
                    } else {
                        if run.len() > best.0.len() {
                            *best = (std::mem::take(&mut run), run_off.0, run_off.1);
                        } else {
                            run.clear();
                        }
                        walk(it, mn, mx, best);
                    }
                    let (a, b) = ast_len(it);
                    mn += a as isize;
                    mx = match (mx, b) {
                        (Some(x), Some(y)) => Some(x + y as isize),
                        _ => None,
                    };
                }
                if run.len() > best.0.len() {
                    *best = (run, run_off.0, run_off.1);
                }
            }
            Ast::Repeat { node, min, .. } if *min >= 1 => {
                // First copy is required at this offset; a literal
                // node repeated min times is a required run.
                let mut lit = Vec::new();
                if exact_literal(node, &mut lit) && !lit.is_empty() {
                    let mut run = Vec::new();
                    for _ in 0..*min {
                        run.extend_from_slice(&lit);
                    }
                    if run.len() > best.0.len() {
                        *best = (run, min_off, max_off);
                    }
                } else {
                    walk(node, min_off, max_off, best);
                }
            }
            Ast::Capture { node, .. } => walk(node, min_off, max_off, best),
            Ast::Class(c) => {
                if let Some(b) = class_is_single(c) {
                    if best.0.is_empty() {
                        *best = (vec![b], min_off, max_off);
                    }
                }
            }
            // A literal inside a positive lookahead must occur at
            // the lookahead position, so it is a required literal
            // at this offset (`\w+(?=@)` needs an `@`;
            // `(?=\d{4}-)\d{4}` needs `-` four bytes in). A
            // literal inside a positive lookbehind must occur
            // ending within its width range before this position,
            // so it is a required literal at a negative offset
            // (`(?<=status=)\d+` needs `status=` ending exactly
            // at the match start). Negative lookaround requires
            // absence, never presence.
            Ast::Look {
                node,
                positive: true,
                kind: LookKind::Ahead,
            } => walk(node, min_off, max_off, best),
            Ast::Look {
                node,
                positive: true,
                kind: LookKind::Behind(wmin, wmax),
            } => {
                // Two candidate required literals:
                // (a) a literal suffix of the inner pattern ends
                //     exactly at this position, whatever the
                //     width: `(?<=\d{2,3} )` needs a space at
                //     offset -1, `(?<=WARN |ERROR )` needs
                //     `R ` at offset -2;
                // (b) the longest literal inside, at a loose
                //     offset range: `(?<=status=(?:200|404) )`
                //     needs `status=` 11 bytes back, which beats
                //     the 1-byte space suffix.
                // Longer wins; ties go to the tighter offset
                // range.
                let mut cands: Vec<(Vec<u8>, isize, Option<isize>)> = Vec::new();
                let mut inner: (Vec<u8>, isize, Option<isize>) = (Vec::new(), 0, Some(0));
                walk(node, 0, Some(0), &mut inner);
                if let (lit, omin, Some(omax)) = inner {
                    if !lit.is_empty() {
                        // Literal at start+omin..=start+omax for a
                        // sub-match of length wmin..=wmax ending
                        // here: relative to this position it is
                        // at omin-wmax ..= omax-wmin.
                        cands.push((
                            lit,
                            min_off + omin - *wmax as isize,
                            max_off.map(|mx| mx + omax - *wmin as isize),
                        ));
                    }
                }
                let suffix = suffix_literal(node);
                if !suffix.is_empty() {
                    let len = suffix.len() as isize;
                    cands.push((suffix, min_off - len, max_off.map(|mx| mx - len)));
                }
                for cand in cands {
                    let better = if cand.0.len() != best.0.len() {
                        cand.0.len() > best.0.len()
                    } else {
                        let range = |c: &(Vec<u8>, isize, Option<isize>)| {
                            c.2.map_or(isize::MAX, |mx| mx - c.1)
                        };
                        range(&cand) < range(best)
                    };
                    if better {
                        *best = cand;
                    }
                }
            }
            _ => {}
        }
    }
    let mut best = (Vec::new(), 0, Some(0));
    walk(ast, 0, Some(0), &mut best);
    best
}

// ---- SIMD first-byte-set scan ------------------------------------------

/// Nibble tables for AVX2 set membership: byte b is in the set iff
/// `lo[b & 15] & hi[b >> 4]` has the 0x80 flag (Teddy-style).
fn class_tables(c: &Class) -> ([u8; 32], [u8; 32]) {
    let mut lo = [0u8; 32];
    let mut hi = [0u8; 32];
    for b in 0..=255u8 {
        if class_has(c, b) {
            lo[(b & 15) as usize] |= 0x80;
            lo[16 + (b & 15) as usize] |= 0x80;
            hi[(b >> 4) as usize] |= 0x80;
            hi[16 + (b >> 4) as usize] |= 0x80;
        }
    }
    (lo, hi)
}

/// First index >= `from` whose byte is in `class`.
/// The set's bytes when it has 1..=3 members (memchr-family
/// territory), else `None`.
fn small_set_bytes(class: &Class) -> Option<([u8; 3], usize)> {
    let mut out = [0u8; 3];
    let mut n = 0usize;
    for (w, &word) in class.iter().enumerate() {
        let mut word = word;
        while word != 0 {
            if n == 3 {
                return None;
            }
            out[n] = (w * 64 + word.trailing_zeros() as usize) as u8;
            n += 1;
            word &= word - 1;
        }
    }
    if n == 0 {
        None
    } else {
        Some((out, n))
    }
}

#[cfg_attr(
    not(any(
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "aarch64", target_feature = "neon")
    )),
    allow(unused_variables)
)]
fn find_in_set(
    class: &Class,
    tables: &([u8; 32], [u8; 32]),
    hay: &[u8],
    from: usize,
) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        if hay.len().saturating_sub(from) >= 32 && is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked at runtime; only full 32-byte
            // chunks inside the slice are loaded.
            return unsafe { find_in_set_avx2(class, tables, hay, from) };
        }
    }
    #[cfg(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    {
        if hay.len().saturating_sub(from) >= 16 {
            return find_in_set_16(class, tables, hay, from);
        }
    }
    // Small sets go through memchr/memchr2/memchr3 (SWAR/SIMD)
    // instead of a per-byte class test: literal-alternation
    // first bytes like {E, W} or {E, W, F} are the common case
    // on scalar targets.
    if let Some((small, n)) = small_set_bytes(class) {
        return match n {
            1 => super::memchr(small[0], hay, from),
            2 => super::memchr2(small[0], small[1], hay, from),
            _ => super::memchr3(small[0], small[1], small[2], hay, from),
        };
    }
    hay[from.min(hay.len())..]
        .iter()
        .position(|&b| class_has(class, b))
        .map(|o| from + o)
}

/// 16-byte twin of `find_in_set_avx2` (wasm simd128 / NEON
/// nibble-table scan; tables' first 16 entries are the table,
/// the AVX2 layout duplicates them per lane).
#[cfg(any(
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(target_arch = "aarch64", target_feature = "neon")
))]
fn find_in_set_16(
    class: &Class,
    tables: &([u8; 32], [u8; 32]),
    hay: &[u8],
    from: usize,
) -> Option<usize> {
    use super::simd16;
    let lo_t = simd16::load_table(tables.0[..16].try_into().unwrap());
    let hi_t = simd16::load_table(tables.1[..16].try_into().unwrap());
    let mut i = from;
    while i + 64 <= hay.len() {
        // SAFETY: i+64 <= len; four in-bounds loads.
        let masks = unsafe {
            [
                simd16::nibble_mask(simd16::load(hay.as_ptr().add(i)), lo_t, hi_t),
                simd16::nibble_mask(simd16::load(hay.as_ptr().add(i + 16)), lo_t, hi_t),
                simd16::nibble_mask(simd16::load(hay.as_ptr().add(i + 32)), lo_t, hi_t),
                simd16::nibble_mask(simd16::load(hay.as_ptr().add(i + 48)), lo_t, hi_t),
            ]
        };
        if !(masks[0] | masks[1] | masks[2] | masks[3]).is_empty() {
            for (blk, mut mask) in masks.into_iter().enumerate() {
                while !mask.is_empty() {
                    let bit = mask.pop_first();
                    // Verify: nibble tables can false-positive.
                    if class_has(class, hay[i + blk * 16 + bit]) {
                        return Some(i + blk * 16 + bit);
                    }
                }
            }
        }
        i += 64;
    }
    while i + 16 <= hay.len() {
        // SAFETY: i+16 <= len.
        let mut mask =
            unsafe { simd16::nibble_mask(simd16::load(hay.as_ptr().add(i)), lo_t, hi_t) };
        while !mask.is_empty() {
            let bit = mask.pop_first();
            if class_has(class, hay[i + bit]) {
                return Some(i + bit);
            }
        }
        i += 16;
    }
    hay[i..]
        .iter()
        .position(|&b| class_has(class, b))
        .map(|o| i + o)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_in_set_avx2(
    class: &Class,
    tables: &([u8; 32], [u8; 32]),
    hay: &[u8],
    from: usize,
) -> Option<usize> {
    use core::arch::x86_64::*;
    // SAFETY: tables are 32-byte arrays; chunk loads stay in-bounds
    // per the loop condition.
    unsafe {
        let lo_t = _mm256_loadu_si256(tables.0.as_ptr() as *const __m256i);
        let hi_t = _mm256_loadu_si256(tables.1.as_ptr() as *const __m256i);
        let nib = _mm256_set1_epi8(0x0f);
        let ptr = hay.as_ptr();
        let mut i = from;
        while i + 32 <= hay.len() {
            let chunk = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let lo = _mm256_shuffle_epi8(lo_t, _mm256_and_si256(chunk, nib));
            let hi = _mm256_shuffle_epi8(hi_t, _mm256_and_si256(_mm256_srli_epi16(chunk, 4), nib));
            let mask = _mm256_movemask_epi8(_mm256_and_si256(lo, hi)) as u32;
            if mask != 0 {
                // Verify: nibble tables can false-positive when the
                // set is not a union of nibble rectangles.
                let mut m = mask;
                while m != 0 {
                    let bit = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if class_has(class, hay[i + bit]) {
                        return Some(i + bit);
                    }
                }
            }
            i += 32;
        }
        hay[i..]
            .iter()
            .position(|&b| class_has(class, b))
            .map(|o| i + o)
    }
}

/// Streaming first-byte-set candidate scan: one AVX2 pass over
/// 32-byte chunks, invoking `f(cand)` per candidate in order.
/// `f` returns the resume position (> cand; match end, or
/// cand + 1 on failure; > hay.len() stops the scan). Avoids
/// restarting a set search per match in dense-match counts.
fn scan_set_candidates<F: FnMut(usize) -> usize>(
    first: &Class,
    tables: &([u8; 32], [u8; 32]),
    hay: &[u8],
    from: usize,
    f: &mut F,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if hay.len().saturating_sub(from) >= 32 && is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 runtime-checked; chunk loads in-bounds.
            unsafe { scan_set_candidates_avx2(first, tables, hay, from, f) };
            return;
        }
    }
    #[cfg(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    {
        if hay.len().saturating_sub(from) >= 16 {
            scan_set_candidates_16(first, tables, hay, from, f);
            return;
        }
    }
    if small_set_bytes(first).is_some() {
        // Jump candidate to candidate with memchr-family scans
        // instead of testing every byte.
        let mut pos = from;
        while pos < hay.len() {
            match find_in_set(first, tables, hay, pos) {
                Some(cand) => {
                    pos = f(cand);
                    if pos > hay.len() {
                        return;
                    }
                }
                None => return,
            }
        }
        return;
    }
    let mut pos = from;
    while pos < hay.len() {
        if class_has(first, hay[pos]) {
            pos = f(pos);
            if pos > hay.len() {
                return;
            }
        } else {
            pos += 1;
        }
    }
}

/// 16-byte twin of `scan_set_candidates_avx2`.
#[cfg(any(
    all(target_arch = "wasm32", target_feature = "simd128"),
    all(target_arch = "aarch64", target_feature = "neon")
))]
fn scan_set_candidates_16<F: FnMut(usize) -> usize>(
    first: &Class,
    tables: &([u8; 32], [u8; 32]),
    hay: &[u8],
    from: usize,
    f: &mut F,
) {
    use super::simd16;
    let lo_t = simd16::load_table(tables.0[..16].try_into().unwrap());
    let hi_t = simd16::load_table(tables.1[..16].try_into().unwrap());
    let mut i = from;
    let mut resume = from;
    while i + 64 <= hay.len() {
        // SAFETY: i+64 <= len.
        let masks = unsafe {
            [
                simd16::nibble_mask(simd16::load(hay.as_ptr().add(i)), lo_t, hi_t),
                simd16::nibble_mask(simd16::load(hay.as_ptr().add(i + 16)), lo_t, hi_t),
                simd16::nibble_mask(simd16::load(hay.as_ptr().add(i + 32)), lo_t, hi_t),
                simd16::nibble_mask(simd16::load(hay.as_ptr().add(i + 48)), lo_t, hi_t),
            ]
        };
        for (blk, mut mask) in masks.into_iter().enumerate() {
            let base = i + blk * 16;
            if resume > base {
                if resume >= base + 16 {
                    continue;
                }
                mask.drop_below(resume - base);
            }
            while !mask.is_empty() {
                let bit = mask.pop_first();
                let cand = base + bit;
                if cand < resume {
                    continue;
                }
                if class_has(first, hay[cand]) {
                    resume = f(cand);
                    if resume > hay.len() {
                        return;
                    }
                    if resume > base && resume < base + 16 {
                        mask.drop_below(resume - base);
                    }
                }
            }
        }
        i += 64;
        if i < resume {
            i = resume;
        }
    }
    while i + 16 <= hay.len() {
        // SAFETY: i+16 <= len.
        let mut mask =
            unsafe { simd16::nibble_mask(simd16::load(hay.as_ptr().add(i)), lo_t, hi_t) };
        while !mask.is_empty() {
            let bit = mask.pop_first();
            let cand = i + bit;
            if cand < resume {
                continue;
            }
            if class_has(first, hay[cand]) {
                resume = f(cand);
                if resume > hay.len() {
                    return;
                }
                if resume >= i + 16 {
                    break;
                }
                if resume > i {
                    mask.drop_below(resume - i);
                }
            }
        }
        i += 16;
        if i < resume {
            i = resume;
        }
    }
    let mut pos = resume.max(i);
    while pos < hay.len() {
        if class_has(first, hay[pos]) {
            pos = f(pos);
            if pos > hay.len() {
                return;
            }
        } else {
            pos += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_set_candidates_avx2<F: FnMut(usize) -> usize>(
    first: &Class,
    tables: &([u8; 32], [u8; 32]),
    hay: &[u8],
    from: usize,
    f: &mut F,
) {
    use core::arch::x86_64::*;
    // SAFETY: tables are 32-byte arrays; loads stay in-bounds per
    // the loop condition (i + 32 <= len).
    unsafe {
        let lo_t = _mm256_loadu_si256(tables.0.as_ptr() as *const __m256i);
        let hi_t = _mm256_loadu_si256(tables.1.as_ptr() as *const __m256i);
        let nib = _mm256_set1_epi8(0x0f);
        let ptr = hay.as_ptr();
        let mut i = from;
        let mut resume = from;
        // 128-byte blocks: masks for 4 chunks computed up front so
        // the shuffle chains pipeline ahead of candidate handling.
        while i + 128 <= hay.len() {
            let mut masks = [0u32; 4];
            for (blk, m) in masks.iter_mut().enumerate() {
                let chunk = _mm256_loadu_si256(ptr.add(i + blk * 32) as *const __m256i);
                let lo = _mm256_shuffle_epi8(lo_t, _mm256_and_si256(chunk, nib));
                let hi =
                    _mm256_shuffle_epi8(hi_t, _mm256_and_si256(_mm256_srli_epi16(chunk, 4), nib));
                *m = _mm256_movemask_epi8(_mm256_and_si256(lo, hi)) as u32;
            }
            for (blk, mut mask) in masks.into_iter().enumerate() {
                let base = i + blk * 32;
                if resume > base {
                    if resume >= base + 32 {
                        continue;
                    }
                    mask &= u32::MAX << (resume - base);
                }
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let cand = base + bit;
                    if cand < resume {
                        continue;
                    }
                    if class_has(first, hay[cand]) {
                        resume = f(cand);
                        if resume > hay.len() {
                            return;
                        }
                        if resume > base && resume < base + 32 {
                            mask &= u32::MAX << (resume - base);
                        }
                    }
                }
            }
            i += 128;
            if i < resume {
                i = resume;
            }
        }
        while i + 32 <= hay.len() {
            let chunk = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
            let lo = _mm256_shuffle_epi8(lo_t, _mm256_and_si256(chunk, nib));
            let hi = _mm256_shuffle_epi8(hi_t, _mm256_and_si256(_mm256_srli_epi16(chunk, 4), nib));
            let mut mask = _mm256_movemask_epi8(_mm256_and_si256(lo, hi)) as u32;
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let cand = i + bit;
                if cand < resume {
                    continue;
                }
                if class_has(first, hay[cand]) {
                    resume = f(cand);
                    if resume > hay.len() {
                        return;
                    }
                    if resume >= i + 32 {
                        break;
                    }
                    if resume > i {
                        // Drop candidate bits inside the match.
                        mask &= u32::MAX << (resume - i);
                    }
                }
            }
            i += 32;
            if i < resume {
                i = resume;
            }
        }
        let mut pos = resume.max(i);
        while pos < hay.len() {
            if class_has(first, hay[pos]) {
                pos = f(pos);
                if pos > hay.len() {
                    return;
                }
            } else {
                pos += 1;
            }
        }
    }
}

// ---- Anchored tail plan --------------------------------------------------
//
// Flat plan for patterns shaped as a sequence of literals, single
// classes, class runs, assertions, and literal alternations —
// the common log-extraction shapes (`status=\d+`,
// `status=(200|404|500)`, `ms=\d{2,3}\b`). Anchored attempts run
// this interpreter instead of bailing to the DFA per candidate.
// Backtracking is bounded by a step cap; exceeding it bails to
// the DFA/Pike path, so worst-case behaviour stays linear.

#[derive(Debug, Clone)]
struct RunSpec {
    digit: bool,
    class: Class,
    neg_class: Class,
    neg_tables: ([u8; 32], [u8; 32]),
    min: u32,
    max: Option<u32>,
    greedy: bool,
}

#[derive(Debug, Clone)]
enum PlanItem {
    Lit(Vec<u8>),
    Class(Class),
    Run(RunSpec),
    Assert(Assert),
    /// Zero-width lookaround sub-regex + polarity + direction.
    Look(Box<Regex>, bool, LookKind),
    AltLit(Vec<Vec<u8>>),
    /// Alternation of class runs, e.g. `[A-Z]+|[a-z]+`.
    AltRun(Vec<RunSpec>),
    /// Repeat of a plannable sequence, e.g. `(\d+-?)+`.
    SeqRepeat {
        seq: Vec<PlanItem>,
        min: u32,
        max: Option<u32>,
        greedy: bool,
    },
}

fn make_run(class: Class, min: u32, max: Option<u32>, greedy: bool) -> RunSpec {
    let neg_class = neg(class);
    RunSpec {
        digit: class == digit_class(),
        neg_tables: class_tables(&neg_class),
        class,
        neg_class,
        min,
        max,
        greedy,
    }
}

fn plan_exact_literal(ast: &Ast, out: &mut Vec<u8>) -> bool {
    match ast {
        Ast::Class(c) => match class_is_single(c) {
            Some(b) => {
                out.push(b);
                true
            }
            None => false,
        },
        Ast::Concat(items) => {
            let save = out.len();
            for it in items {
                if !plan_exact_literal(it, out) {
                    out.truncate(save);
                    return false;
                }
            }
            true
        }
        Ast::Capture { node, .. } => plan_exact_literal(node, out),
        Ast::Repeat { node, min, max, .. } if *max == Some(*min) => {
            let mut one = Vec::new();
            if plan_exact_literal(node, &mut one) {
                for _ in 0..*min {
                    out.extend_from_slice(&one);
                }
                true
            } else {
                false
            }
        }
        Ast::Empty => true,
        _ => false,
    }
}

fn plan_push_lit(items: &mut Vec<PlanItem>, lit: &[u8]) {
    if lit.is_empty() {
        return;
    }
    if let Some(PlanItem::Lit(prev)) = items.last_mut() {
        prev.extend_from_slice(lit);
    } else {
        items.push(PlanItem::Lit(lit.to_vec()));
    }
}

fn plan_push_run(
    items: &mut Vec<PlanItem>,
    class: Class,
    min: u32,
    max: Option<u32>,
    greedy: bool,
) {
    if max == Some(0) {
        return;
    }
    if min == 1 && max == Some(1) {
        match class_is_single(&class) {
            Some(b) => plan_push_lit(items, &[b]),
            None => items.push(PlanItem::Class(class)),
        }
        return;
    }
    items.push(PlanItem::Run(make_run(class, min, max, greedy)));
}

/// Append `ast` to the plan; false if the shape is not plannable.
fn plan_push(ast: &Ast, items: &mut Vec<PlanItem>) -> bool {
    if items.len() > 64 {
        return false;
    }
    match ast {
        Ast::Empty => true,
        Ast::Assert(a) => {
            items.push(PlanItem::Assert(*a));
            true
        }
        Ast::Look {
            node,
            positive,
            kind,
        } => match Regex::from_ast((**node).clone()) {
            Ok(sub) => {
                items.push(PlanItem::Look(Box::new(sub), *positive, *kind));
                true
            }
            Err(_) => false,
        },
        Ast::Class(c) => {
            plan_push_run(items, *c, 1, Some(1), true);
            true
        }
        Ast::Capture { node, .. } => plan_push(node, items),
        Ast::Backref(_) => false,
        Ast::Concat(sub) => sub.iter().all(|it| plan_push(it, items)),
        Ast::Alt(alts) => {
            // Literal alternation, or single-byte class union
            // (branch priority cannot affect the end position).
            let mut lits = Vec::new();
            let mut union: Class = [0; 4];
            let mut all_lit = true;
            let mut all_class = true;
            for a in alts {
                let mut lit = Vec::new();
                if plan_exact_literal(a, &mut lit) && lit.len() <= 64 {
                    lits.push(lit);
                } else {
                    all_lit = false;
                }
                match a {
                    Ast::Class(c) => class_union(&mut union, c),
                    _ => all_class = false,
                }
            }
            // Alternation of class runs: `[A-Z]+|[a-z]+`.
            let mut runs: Vec<RunSpec> = Vec::new();
            let mut all_runs = alts.len() <= 16;
            for a in alts {
                match a {
                    Ast::Class(c) => runs.push(make_run(*c, 1, Some(1), true)),
                    Ast::Repeat {
                        node,
                        min,
                        max,
                        greedy,
                    } => match node.as_ref() {
                        Ast::Class(c) => runs.push(make_run(*c, *min, *max, *greedy)),
                        _ => all_runs = false,
                    },
                    _ => all_runs = false,
                }
            }
            if all_lit && lits.len() <= 16 {
                if lits.iter().all(|l| l.len() == 1) {
                    let mut c: Class = [0; 4];
                    for l in &lits {
                        class_set(&mut c, l[0]);
                    }
                    plan_push_run(items, c, 1, Some(1), true);
                } else {
                    items.push(PlanItem::AltLit(lits));
                }
                true
            } else if all_class {
                plan_push_run(items, union, 1, Some(1), true);
                true
            } else if all_runs && runs.iter().any(|r| r.max != Some(1)) {
                items.push(PlanItem::AltRun(runs));
                true
            } else {
                false
            }
        }
        Ast::Repeat {
            node,
            min,
            max,
            greedy,
        } => {
            let (min, max, greedy) = (*min, *max, *greedy);
            match node.as_ref() {
                Ast::Class(c) => {
                    plan_push_run(items, *c, min, max, greedy);
                    true
                }
                Ast::Concat(sub) if sub.len() == 1 => plan_push(
                    &Ast::Repeat {
                        node: Box::new(sub[0].clone()),
                        min,
                        max,
                        greedy,
                    },
                    items,
                ),
                _ => {
                    let mut lit = Vec::new();
                    if plan_exact_literal(node, &mut lit) {
                        if max == Some(min) {
                            let mut full = Vec::new();
                            for _ in 0..min {
                                full.extend_from_slice(&lit);
                            }
                            if full.len() > 4096 {
                                return false;
                            }
                            plan_push_lit(items, &full);
                            return true;
                        }
                        if lit.len() == 1 {
                            plan_push_run(items, class_single(lit[0]), min, max, greedy);
                            return true;
                        }
                        if min == 0 && max == Some(1) {
                            let branches = if greedy {
                                vec![lit, Vec::new()]
                            } else {
                                vec![Vec::new(), lit]
                            };
                            items.push(PlanItem::AltLit(branches));
                            return true;
                        }
                    }
                    // Repeat of a plannable sequence: `(\d+-?)+`,
                    // `(?:ERROR|WARN)+`. The sequence must consume
                    // at least one byte on some path through its
                    // first item, or be able to match empty only
                    // via bounded items (step cap guards the rest).
                    if let Some(seq) = build_plan(node) {
                        if seq.len() <= 16 {
                            items.push(PlanItem::SeqRepeat {
                                seq,
                                min,
                                max,
                                greedy,
                            });
                            return true;
                        }
                    }
                    false
                }
            }
        }
    }
}

fn build_plan(ast: &Ast) -> Option<Vec<PlanItem>> {
    let mut items = Vec::new();
    if plan_push(ast, &mut items) && !items.is_empty() && items.len() <= 64 {
        Some(items)
    } else {
        None
    }
}

fn plan_item_can_empty(item: &PlanItem) -> bool {
    match item {
        PlanItem::Lit(l) => l.is_empty(),
        PlanItem::Class(_) => false,
        PlanItem::Run(r) => r.min == 0,
        PlanItem::Assert(_) | PlanItem::Look(..) => true,
        PlanItem::AltLit(branches) => branches.iter().any(|b| b.is_empty()),
        PlanItem::AltRun(runs) => runs.iter().any(|r| r.min == 0),
        PlanItem::SeqRepeat { seq, min, .. } => *min == 0 || seq.iter().all(plan_item_can_empty),
    }
}

fn plan_item_first(item: &PlanItem) -> Option<Class> {
    match item {
        PlanItem::Lit(l) => l.first().map(|&b| class_single(b)),
        PlanItem::Class(c) => Some(*c),
        PlanItem::Run(r) => Some(r.class),
        PlanItem::Assert(_) | PlanItem::Look(..) => None,
        PlanItem::AltRun(runs) => {
            let mut c: Class = [0; 4];
            for r in runs {
                class_union(&mut c, &r.class);
            }
            Some(c)
        }
        PlanItem::SeqRepeat { seq, .. } => seq.first().and_then(plan_item_first),
        PlanItem::AltLit(branches) => {
            let mut c: Class = [0; 4];
            for b in branches {
                if let Some(&first) = b.first() {
                    class_set(&mut c, first);
                }
            }
            Some(c)
        }
    }
}

/// Plan usable for dense candidate scanning: every run is either
/// bounded, a tail run, or followed by a disjoint first byte, so
/// a failed attempt cannot rescan an unbounded span per candidate.
fn plan_candidate_safe(items: &[PlanItem]) -> bool {
    fn run_safe(class: &Class, min: u32, max: Option<u32>, items: &[PlanItem], i: usize) -> bool {
        if min > 1024 {
            return false;
        }
        let tail = items[i + 1..]
            .iter()
            .all(|it| matches!(it, PlanItem::Assert(_) | PlanItem::Look(..)));
        let bounded = matches!(max, Some(m) if m - min <= 64);
        let disjoint_next = match items.get(i + 1) {
            Some(next) if !plan_item_can_empty(next) => match plan_item_first(next) {
                Some(first) => (0..4).all(|w| class[w] & first[w] == 0),
                None => false,
            },
            _ => false,
        };
        tail || bounded || disjoint_next
    }
    for (i, item) in items.iter().enumerate() {
        match item {
            PlanItem::Run(r) => {
                if !run_safe(&r.class, r.min, r.max, items, i) {
                    return false;
                }
            }
            PlanItem::AltRun(runs) => {
                // Each branch run must be safe against what follows
                // the alternation; branch classes may overlap (the
                // interpreter tries them in order, step-capped).
                for r in runs {
                    if !run_safe(&r.class, r.min, r.max, items, i) {
                        return false;
                    }
                }
            }
            PlanItem::SeqRepeat { seq, .. } => {
                // Sequence itself must be candidate-safe and make
                // progress: first item cannot match empty, so each
                // iteration consumes input (or fails fast).
                if !plan_candidate_safe(seq) || seq.first().map_or(true, plan_item_can_empty) {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

/// After a failed anchored attempt at `cand`, positions inside a
/// leading greedy run cannot match either when the next item's
/// first byte is disjoint from the run class: a start inside the
/// run sees the same run end and the same suffix. Returns the
/// run end to resume scanning from, when that applies.
fn plan_fail_skip(items: &[PlanItem], hay: &[u8], cand: usize) -> Option<usize> {
    let (run, next) = match (items.first(), items.get(1)) {
        (Some(PlanItem::Run(r)), Some(next)) => (r, next),
        _ => return None,
    };
    if !run.greedy || run.min == 0 {
        return None;
    }
    if matches!(next, PlanItem::Look(..)) {
        // Leading unbounded run + lookaround (`\d+(?= ms=)`,
        // `\d+(?<=5)`): a start inside the run tries a subset
        // of the lookaround positions the failed attempt already
        // tried (same run end, shorter lengths), so the whole
        // run can be skipped.
        if run.max.is_some() {
            return None;
        }
    } else {
        if plan_item_can_empty(next) {
            return None;
        }
        let first = plan_item_first(next)?;
        if (0..4).any(|w| run.class[w] & first[w] != 0) {
            return None;
        }
    }
    let cap = run.max.map(|m| m as usize).unwrap_or(usize::MAX);
    let len = plan_run_len(
        run.digit,
        &run.class,
        &run.neg_class,
        &run.neg_tables,
        hay,
        cand,
        cap,
    );
    if len > 0 {
        Some(cand + len)
    } else {
        None
    }
}

fn assert_ok_at(a: Assert, hay: &[u8], pos: usize) -> bool {
    match a {
        Assert::StartText | Assert::StartLine => pos == 0,
        Assert::EndText | Assert::EndLine => pos == hay.len(),
        Assert::WordB | Assert::NotWordB => {
            let before = pos > 0 && is_word(hay[pos - 1]);
            let after = pos < hay.len() && is_word(hay[pos]);
            (before != after) == (a == Assert::WordB)
        }
    }
}

/// Length of the class run at `pos`, capped at `cap` bytes.
#[inline(always)]
fn plan_run_len(
    digit: bool,
    class: &Class,
    neg_class: &Class,
    neg_tables: &([u8; 32], [u8; 32]),
    hay: &[u8],
    pos: usize,
    cap: usize,
) -> usize {
    let limit = hay.len().min(pos.saturating_add(cap));
    let mut i = pos;
    let scalar_end = limit.min(pos + 16);
    if digit {
        // Iterator form: no per-byte bounds check in the
        // dense-candidate tail (109k digit runs per race).
        i += hay[i..scalar_end]
            .iter()
            .take_while(|&&b| b.wrapping_sub(b'0') <= 9)
            .count();
    } else {
        i += hay[i..scalar_end]
            .iter()
            .take_while(|&&b| class_has(class, b))
            .count();
    }
    if i == scalar_end && i < limit {
        // Long run: SIMD scan for the first byte outside the class.
        return match find_in_set(neg_class, neg_tables, hay, i) {
            Some(j) => j.min(limit) - pos,
            None => limit - pos,
        };
    }
    i - pos
}

const PLAN_MAX_STEPS: u32 = 4096;

/// Zero-width plan item holds at `pos` (assertions, lookaround).
fn plan_zero_ok(item: &PlanItem, hay: &[u8], pos: usize) -> bool {
    match item {
        PlanItem::Assert(a) => assert_ok_at(*a, hay, pos),
        PlanItem::Look(sub, positive, kind) => sub.look_ok(hay, pos, *positive, *kind),
        _ => unreachable!("plan_zero_ok on consuming item"),
    }
}

/// Iterative plan match for the non-branching prefix of items;
/// delegates to the recursive matcher at the first item that
/// needs backtracking. `items` may be a suffix of a plan (prefix
/// literal already verified by the candidate scan).
fn plan_match_items(items: &[PlanItem], hay: &[u8], start: usize) -> Result<Option<usize>, ()> {
    let mut idx = 0usize;
    let mut pos = start;
    while idx < items.len() {
        match &items[idx] {
            PlanItem::Lit(lit) => {
                if !hay[pos.min(hay.len())..].starts_with(lit) {
                    return Ok(None);
                }
                pos += lit.len();
                idx += 1;
            }
            PlanItem::Class(c) => {
                if pos >= hay.len() || !class_has(c, hay[pos]) {
                    return Ok(None);
                }
                pos += 1;
                idx += 1;
            }
            PlanItem::Assert(a) => {
                if !assert_ok_at(*a, hay, pos) {
                    return Ok(None);
                }
                idx += 1;
            }
            PlanItem::Look(sub, positive, kind) => {
                if !sub.look_ok(hay, pos, *positive, *kind) {
                    return Ok(None);
                }
                idx += 1;
            }
            PlanItem::AltLit(branches) if idx + 1 == items.len() => {
                for branch in branches {
                    if hay[pos.min(hay.len())..].starts_with(branch) {
                        return Ok(Some(pos + branch.len()));
                    }
                }
                return Ok(None);
            }
            PlanItem::Run(r) => {
                let (digit, class, neg_class, neg_tables, min, max, greedy) = (
                    &r.digit,
                    &r.class,
                    &r.neg_class,
                    &r.neg_tables,
                    &r.min,
                    &r.max,
                    &r.greedy,
                );
                if max == &Some(*min) {
                    // Exact-length run: scalar class checks.
                    let n = *min as usize;
                    if pos + n > hay.len()
                        || !hay[pos..pos + n].iter().all(|&b| {
                            if *digit {
                                b.wrapping_sub(b'0') <= 9
                            } else {
                                class_has(class, b)
                            }
                        })
                    {
                        return Ok(None);
                    }
                    pos += n;
                    idx += 1;
                    continue;
                }
                let cap = max.map(|m| m as usize).unwrap_or(usize::MAX);
                let run = plan_run_len(*digit, class, neg_class, neg_tables, hay, pos, cap);
                if run < *min as usize {
                    return Ok(None);
                }
                let rest = &items[idx + 1..];
                if rest.is_empty() {
                    return Ok(Some(pos + if *greedy { run } else { *min as usize }));
                }
                if rest
                    .iter()
                    .all(|it| matches!(it, PlanItem::Assert(_) | PlanItem::Look(..)))
                {
                    // Try lengths in priority order against the
                    // trailing zero-width items only.
                    let (lo, hi) = (*min as usize, run);
                    let mut len = if *greedy { hi } else { lo };
                    loop {
                        if rest.iter().all(|it| plan_zero_ok(it, hay, pos + len)) {
                            return Ok(Some(pos + len));
                        }
                        if *greedy {
                            if len == lo {
                                return Ok(None);
                            }
                            len -= 1;
                        } else {
                            if len == hi {
                                return Ok(None);
                            }
                            len += 1;
                        }
                    }
                }
                let deterministic = *greedy
                    && match items.get(idx + 1) {
                        Some(next) if !plan_item_can_empty(next) => match plan_item_first(next) {
                            Some(first) => (0..4).all(|w| class[w] & first[w] == 0),
                            None => false,
                        },
                        _ => false,
                    };
                if deterministic {
                    pos += run;
                    idx += 1;
                    continue;
                }
                break; // branching run: recursive matcher
            }
            PlanItem::SeqRepeat {
                seq,
                min,
                max,
                greedy: true,
            } if idx + 1 == items.len() => {
                // Tail repeat of `[run, optional single byte]`
                // (`(\d+-?)+`): iterate directly, no recursion.
                if let [PlanItem::Run(r), PlanItem::AltLit(branches)] = seq.as_slice() {
                    let n_singles = branches.iter().filter(|b| b.len() == 1).count();
                    if branches.iter().any(|b| b.is_empty())
                        && n_singles + 1 == branches.len()
                        && r.greedy
                        && branches
                            .iter()
                            .filter(|b| b.len() == 1)
                            .all(|b| !class_has(&r.class, b[0]))
                    {
                        let mut done = 0u32;
                        loop {
                            if max.is_some_and(|m| done >= m) {
                                break;
                            }
                            let cap = r.max.map(|m| m as usize).unwrap_or(usize::MAX);
                            let run = plan_run_len(
                                r.digit,
                                &r.class,
                                &r.neg_class,
                                &r.neg_tables,
                                hay,
                                pos,
                                cap,
                            );
                            if run < r.min as usize {
                                break;
                            }
                            pos += run;
                            done += 1;
                            if pos < hay.len()
                                && branches.iter().any(|b| b.len() == 1 && b[0] == hay[pos])
                            {
                                pos += 1;
                            } else {
                                break;
                            }
                        }
                        return Ok(if done >= *min { Some(pos) } else { None });
                    }
                }
                break;
            }
            _ => break, // AltLit with following items
        }
    }
    if idx == items.len() {
        return Ok(Some(pos));
    }
    let mut steps = 0;
    plan_match_go(items, idx, hay, pos, &mut steps, &PlanCont::Done)
}

/// Anchored plan match at `start`. Err(()) = step cap exceeded,
/// caller falls back to DFA/Pike from the same start.
/// Continuation for plan backtracking across sequence repeats.
enum PlanCont<'a> {
    Done,
    Item {
        items: &'a [PlanItem],
        idx: usize,
        next: &'a PlanCont<'a>,
    },
    Repeat {
        seq: &'a [PlanItem],
        min: u32,
        max: Option<u32>,
        greedy: bool,
        done: u32,
        iter_start: usize,
        next: &'a PlanCont<'a>,
    },
}

fn plan_apply_cont(
    cont: &PlanCont,
    hay: &[u8],
    pos: usize,
    steps: &mut u32,
) -> Result<Option<usize>, ()> {
    match cont {
        PlanCont::Done => Ok(Some(pos)),
        PlanCont::Item { items, idx, next } => plan_match_go(items, *idx, hay, pos, steps, next),
        PlanCont::Repeat {
            seq,
            min,
            max,
            greedy,
            done,
            iter_start,
            next,
        } => {
            // One iteration finished at `pos`. An empty iteration
            // cannot make progress: it satisfies the minimum and
            // the repeat ends here (Pike semantics for empty loops).
            if pos == *iter_start {
                return plan_apply_cont(next, hay, pos, steps);
            }
            plan_repeat_go(seq, *min, *max, *greedy, *done, hay, pos, steps, next)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_repeat_go(
    seq: &[PlanItem],
    min: u32,
    max: Option<u32>,
    greedy: bool,
    done: u32,
    hay: &[u8],
    pos: usize,
    steps: &mut u32,
    next: &PlanCont,
) -> Result<Option<usize>, ()> {
    *steps += 1;
    // Depth guard: recursion per iteration must stay well inside
    // the stack; deeper repeats bail to the DFA/Pike path, which
    // is linear for shapes like `(a+)+$`.
    if *steps > PLAN_MAX_STEPS || done > 256 {
        return Err(());
    }
    let can_more = max.map_or(true, |m| done < m);
    let try_more = |steps: &mut u32| -> Result<Option<usize>, ()> {
        if !can_more {
            return Ok(None);
        }
        let cont = PlanCont::Repeat {
            seq,
            min,
            max,
            greedy,
            done: done + 1,
            iter_start: pos,
            next,
        };
        plan_match_go(seq, 0, hay, pos, steps, &cont)
    };
    if greedy {
        if let Some(end) = try_more(steps)? {
            return Ok(Some(end));
        }
        if done >= min {
            return plan_apply_cont(next, hay, pos, steps);
        }
        Ok(None)
    } else {
        if done >= min {
            if let Some(end) = plan_apply_cont(next, hay, pos, steps)? {
                return Ok(Some(end));
            }
        }
        try_more(steps)
    }
}

fn plan_match_go(
    items: &[PlanItem],
    idx: usize,
    hay: &[u8],
    pos: usize,
    steps: &mut u32,
    cont: &PlanCont,
) -> Result<Option<usize>, ()> {
    *steps += 1;
    if *steps > PLAN_MAX_STEPS {
        return Err(());
    }
    let item = match items.get(idx) {
        None => return plan_apply_cont(cont, hay, pos, steps),
        Some(it) => it,
    };
    let rest = PlanCont::Item {
        items,
        idx: idx + 1,
        next: cont,
    };
    match item {
        PlanItem::Lit(lit) => {
            if hay[pos.min(hay.len())..].starts_with(lit) {
                plan_match_go(items, idx + 1, hay, pos + lit.len(), steps, cont)
            } else {
                Ok(None)
            }
        }
        PlanItem::Class(c) => {
            if pos < hay.len() && class_has(c, hay[pos]) {
                plan_match_go(items, idx + 1, hay, pos + 1, steps, cont)
            } else {
                Ok(None)
            }
        }
        PlanItem::Assert(a) => {
            if assert_ok_at(*a, hay, pos) {
                plan_match_go(items, idx + 1, hay, pos, steps, cont)
            } else {
                Ok(None)
            }
        }
        PlanItem::Look(sub, positive, kind) => {
            if sub.look_ok(hay, pos, *positive, *kind) {
                plan_match_go(items, idx + 1, hay, pos, steps, cont)
            } else {
                Ok(None)
            }
        }
        PlanItem::AltLit(branches) => {
            for branch in branches {
                if hay[pos.min(hay.len())..].starts_with(branch) {
                    if let Some(end) =
                        plan_match_go(items, idx + 1, hay, pos + branch.len(), steps, cont)?
                    {
                        return Ok(Some(end));
                    }
                }
            }
            Ok(None)
        }
        PlanItem::AltRun(runs) => {
            for r in runs {
                if let Some(end) = plan_run_lengths(r, hay, pos, steps, &rest)? {
                    return Ok(Some(end));
                }
            }
            Ok(None)
        }
        PlanItem::SeqRepeat {
            seq,
            min,
            max,
            greedy,
        } => plan_repeat_go(seq, *min, *max, *greedy, 0, hay, pos, steps, &rest),
        PlanItem::Run(r) => {
            // Deterministic shortcuts only when the continuation is
            // just the remaining items (no repeat backtracking).
            let plain_rest = matches!(cont, PlanCont::Done);
            let rest_asserts_only = items[idx + 1..]
                .iter()
                .all(|it| matches!(it, PlanItem::Assert(_) | PlanItem::Look(..)));
            let deterministic = plain_rest
                && r.greedy
                && !rest_asserts_only
                && match items.get(idx + 1) {
                    Some(next) if !plan_item_can_empty(next) => match plan_item_first(next) {
                        Some(first) => (0..4).all(|w| r.class[w] & first[w] == 0),
                        None => false,
                    },
                    _ => false,
                };
            if deterministic {
                let cap = r.max.map(|m| m as usize).unwrap_or(usize::MAX);
                let run = plan_run_len(
                    r.digit,
                    &r.class,
                    &r.neg_class,
                    &r.neg_tables,
                    hay,
                    pos,
                    cap,
                );
                if run < r.min as usize {
                    return Ok(None);
                }
                return plan_match_go(items, idx + 1, hay, pos + run, steps, cont);
            }
            // Run followed by a literal: only lengths that put the
            // literal at an occurrence can succeed. Try occurrence
            // positions (priority order) instead of every length —
            // `.*status=` would otherwise backtrack byte by byte.
            if let Some(PlanItem::Lit(lit)) = items.get(idx + 1) {
                if !lit.is_empty() {
                    let cap = r.max.map(|m| m as usize).unwrap_or(usize::MAX);
                    let run = plan_run_len(
                        r.digit,
                        &r.class,
                        &r.neg_class,
                        &r.neg_tables,
                        hay,
                        pos,
                        cap,
                    );
                    if run < r.min as usize {
                        return Ok(None);
                    }
                    let lo = pos + r.min as usize;
                    let hi = pos + run;
                    let mut occ: Vec<usize> = Vec::new();
                    let mut search = lo;
                    while search <= hi {
                        match super::find_substring(hay, lit, search) {
                            Some(rel) if rel <= hi => {
                                occ.push(rel);
                                search = rel + 1;
                            }
                            _ => break,
                        }
                        if occ.len() > 4096 {
                            break;
                        }
                    }
                    if r.greedy {
                        occ.reverse();
                    }
                    for i in occ {
                        *steps += 1;
                        if *steps > PLAN_MAX_STEPS {
                            return Err(());
                        }
                        if let Some(end) = plan_match_go(items, idx + 1, hay, i, steps, cont)? {
                            return Ok(Some(end));
                        }
                    }
                    return Ok(None);
                }
            }
            plan_run_lengths(r, hay, pos, steps, &rest)
        }
    }
}

/// Try run lengths in priority order, applying `cont` at each.
fn plan_run_lengths(
    r: &RunSpec,
    hay: &[u8],
    pos: usize,
    steps: &mut u32,
    cont: &PlanCont,
) -> Result<Option<usize>, ()> {
    let cap = r.max.map(|m| m as usize).unwrap_or(usize::MAX);
    let run = plan_run_len(
        r.digit,
        &r.class,
        &r.neg_class,
        &r.neg_tables,
        hay,
        pos,
        cap,
    );
    if run < r.min as usize {
        return Ok(None);
    }
    let (lo, hi) = (r.min as usize, run);
    let mut len = if r.greedy { hi } else { lo };
    loop {
        *steps += 1;
        if *steps > PLAN_MAX_STEPS {
            return Err(());
        }
        if let Some(end) = plan_apply_cont(cont, hay, pos + len, steps)? {
            return Ok(Some(end));
        }
        if r.greedy {
            if len == lo {
                return Ok(None);
            }
            len -= 1;
        } else {
            if len == hi {
                return Ok(None);
            }
            len += 1;
        }
    }
}

fn plan_match(items: &[PlanItem], hay: &[u8], start: usize) -> Result<Option<usize>, ()> {
    plan_match_items(items, hay, start)
}

// ---- Public API --------------------------------------------------------

/// Iterator returned by [`Regex::find_iter`].
#[derive(Debug, Clone)]
pub struct FindIter<'r, 'h> {
    re: &'r Regex,
    haystack: &'h [u8],
    pos: usize,
    done: bool,
}

impl Iterator for FindIter<'_, '_> {
    type Item = (usize, usize);
    fn next(&mut self) -> Option<(usize, usize)> {
        if self.done || self.pos > self.haystack.len() {
            return None;
        }
        match self.re.find_from(self.haystack, self.pos) {
            Some((s, e)) => {
                self.pos = if e > s { e } else { e + 1 };
                if e == self.haystack.len() && e == s {
                    self.done = true;
                }
                Some((s, e))
            }
            None => {
                self.done = true;
                None
            }
        }
    }
}

/// A compiled regular expression. Compile once, search many times.
#[derive(Debug, Clone)]
pub struct Regex {
    prog: Vec<Inst>,
    start: usize,
    prefix: Vec<u8>,                 // literal every match starts with (may be empty)
    required: Vec<u8>,               // longest literal every match contains
    req_off: (isize, Option<isize>), // offset range of `required` (negative: before match)
    first: Option<Class>,            // possible first bytes
    alt_literals: Vec<Vec<u8>>,      // set when pattern is literal alternation
    anchored: bool,
    first_tables: Option<([u8; 32], [u8; 32])>, // AVX2 tables for `first`
    byte_class: [u8; 256],                      // byte equivalence classes for the DFA
    n_classes: usize,
    dfa_ok: bool,
    has_assert: bool,
    first_candidate: bool,
    plan: Option<Vec<PlanItem>>,
    /// Precomputed dense-candidate tail for prefix-scan shapes
    /// (`worker-\d+`, `INFO(?! user=alice)`): plan is
    /// `[Lit][Run]`, `[Lit][Look exact-lit]`, or `[Lit]` alone,
    /// with the Lit extending `prefix`. The prefix scan
    /// delivers a candidate per line, so the tail check runs
    /// from this descriptor instead of walking the plan (and
    /// re-verifying `lit.starts_with(prefix)`) per candidate.
    prefix_tail: Option<PrefixTail>,
    /// Compiled lookaround sub-regexes, indexed by `Inst::Look`.
    looks: Vec<Regex>,
    /// Present iff the pattern contains a backreference: flat
    /// bytecode for the bounded backtracking VM. When set, the
    /// plan/DFA/alt-literal paths are disabled and anchored
    /// attempts run the VM (prefilters still apply).
    bt: Option<BtProg>,
    /// Required-literal anchor for candidate generation at
    /// unbounded offset (backreference patterns only).
    anchor: Option<Anchor>,
    /// Seek approximation (backreferences -> `.*`), compiled
    /// when no anchor exists.
    seek: Option<Box<Regex>>,
    /// Number of capture groups (excluding group 0).
    n_groups: usize,
}

/// See `Regex::prefix_tail`. `suffix` is the part of the plan
/// literal past the verified prefix (usually empty); `lit_len`
/// is the full plan literal length.
#[derive(Debug, Clone)]
enum PrefixTail {
    Empty {
        suffix: Vec<u8>,
        lit_len: usize,
    },
    Run {
        suffix: Vec<u8>,
        lit_len: usize,
        run: RunSpec,
    },
    LookLit {
        suffix: Vec<u8>,
        lit_len: usize,
        inner: Vec<u8>,
        positive: bool,
    },
}

fn derive_prefix_tail(plan: &Option<Vec<PlanItem>>, prefix: &[u8]) -> Option<PrefixTail> {
    let items = plan.as_deref()?;
    let (lit, rest) = match items {
        [PlanItem::Lit(lit), rest @ ..] => (lit, rest),
        _ => return None,
    };
    if lit.len() < prefix.len() || !lit.starts_with(prefix) {
        return None;
    }
    let suffix = lit[prefix.len()..].to_vec();
    let lit_len = lit.len();
    match rest {
        [] => Some(PrefixTail::Empty { suffix, lit_len }),
        [PlanItem::Run(r)] if r.max != Some(r.min) => Some(PrefixTail::Run {
            suffix,
            lit_len,
            run: r.clone(),
        }),
        [PlanItem::Look(sub, positive, LookKind::Ahead)] => match sub.plan.as_deref() {
            Some([PlanItem::Lit(inner)]) => Some(PrefixTail::LookLit {
                suffix,
                lit_len,
                inner: inner.clone(),
                positive: *positive,
            }),
            _ => None,
        },
        _ => None,
    }
}

impl Regex {
    pub fn new(pattern: &str) -> Result<Regex, RegexError> {
        Self::from_bytes(pattern.as_bytes())
    }

    pub fn from_bytes(pattern: &[u8]) -> Result<Regex, RegexError> {
        let mut parser = Parser::new(pattern);
        let ast = parser.parse_alt()?;
        if parser.pos != pattern.len() {
            return Err(parser.err("unexpected trailing characters (unmatched ')')"));
        }
        Self::from_ast(ast)
    }

    fn from_ast(ast: Ast) -> Result<Regex, RegexError> {
        fn scan(ast: &Ast, has_backref: &mut bool, n_groups: &mut usize) {
            match ast {
                Ast::Backref(_) => *has_backref = true,
                Ast::Capture { idx, node } => {
                    *n_groups = (*n_groups).max(*idx);
                    scan(node, has_backref, n_groups);
                }
                Ast::Concat(items) | Ast::Alt(items) => {
                    for it in items {
                        scan(it, has_backref, n_groups);
                    }
                }
                Ast::Repeat { node, .. } | Ast::Look { node, .. } => {
                    scan(node, has_backref, n_groups)
                }
                Ast::Empty | Ast::Class(_) | Ast::Assert(_) => {}
            }
        }
        let (mut has_backref, mut n_groups) = (false, 0usize);
        scan(&ast, &mut has_backref, &mut n_groups);
        let (prefix, _) = required_literals(&ast);
        let (required, req_min, req_max) = required_literal_offset(&ast);
        let first = first_set(&ast);
        let alt_literals = match &ast {
            Ast::Alt(alts) => {
                let mut lits = Vec::new();
                let mut ok = true;
                for a in alts {
                    let mut lit = Vec::new();
                    // exact literal via required-literal helper shape
                    fn exact(ast: &Ast, out: &mut Vec<u8>) -> bool {
                        match ast {
                            Ast::Class(c) => match class_is_single(c) {
                                Some(b) => {
                                    out.push(b);
                                    true
                                }
                                None => false,
                            },
                            Ast::Concat(items) => items.iter().all(|i| exact(i, out)),
                            Ast::Empty => true,
                            _ => false,
                        }
                    }
                    if exact(a, &mut lit) && !lit.is_empty() {
                        lits.push(lit);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    lits
                } else {
                    Vec::new()
                }
            }
            _ => Vec::new(),
        };
        let alt_literals = if has_backref {
            Vec::new()
        } else {
            alt_literals
        };
        let anchored = anchored_at_start(&ast);
        let mut compiler = Compiler {
            prog: Vec::new(),
            looks: Vec::new(),
        };
        let (start, outs) = compiler.compile(&ast)?;
        let m = compiler.emit(Inst::Match);
        patch_outs(&mut compiler.prog, &outs, m);
        let prog = compiler.prog;
        let plan = if has_backref { None } else { build_plan(&ast) };
        let prefix_tail = derive_prefix_tail(&plan, &prefix);
        let exact_lit = matches!(
            plan.as_deref(),
            Some([PlanItem::Lit(lit)]) if !lit.is_empty() && lit == &prefix
        );
        // Unanchored prefix-tail / alternation / exact-literal
        // searches resolve candidates without the DFA in both
        // `count` and `find_from` (round 19), so building the
        // byte-class table at compile time is dead work on the
        // compile+count race shape. Anchored patterns keep it:
        // anchored attempts can still fall through to the DFA.
        let dfa_unreachable =
            !anchored && (prefix_tail.is_some() || !alt_literals.is_empty() || exact_lit);
        // Byte equivalence classes: two bytes are equivalent when
        // every class instruction treats them the same. DFA
        // transitions key on the class, not the raw byte.
        let mut distinct: Vec<Class> = Vec::new();
        for inst in &prog {
            if let Inst::Class(c, _) = inst {
                if !distinct.contains(c) {
                    distinct.push(*c);
                }
            }
        }
        // Lookaround outcome depends on the haystack around the
        // position, which the DFA transition key cannot capture.
        let dfa_ok = !dfa_unreachable
            && distinct.len() <= 60
            && prog.len() <= 8192
            && compiler.looks.is_empty()
            && !has_backref;
        let mut byte_class = [0u8; 256];
        let mut n_classes = 0usize;
        if dfa_ok {
            // Few distinct signatures: a stack table beats a
            // HashMap allocation on every compile (the site
            // race recompiles per run, and compile time is
            // part of the measured count).
            let mut sig_ids = [(0u64, 0u8); 64];
            for b in 0..=255u8 {
                let mut sig = 0u64;
                for (i, c) in distinct.iter().enumerate() {
                    if class_has(c, b) {
                        sig |= 1u64 << i;
                    }
                }
                let id = match sig_ids[..n_classes].iter().find(|&&(s, _)| s == sig) {
                    Some(&(_, id)) => id,
                    None => {
                        let id = n_classes as u8;
                        sig_ids[n_classes] = (sig, id);
                        n_classes += 1;
                        id
                    }
                };
                byte_class[b as usize] = id;
            }
        }
        let has_assert = prog.iter().any(|i| matches!(i, Inst::Assert(..)));
        let (bt, anchor, seek) = if has_backref {
            let bt = Some(BtProg::compile(&ast, n_groups)?);
            let anchor = derive_anchor(&ast);
            let seek = if anchor.is_none() {
                // Only when the approximation's own search is
                // prefilter-accelerated; otherwise attempting at
                // every first-set position is cheaper than Seek
                // rounds (`(.)\1` approximates to `(.) .*?`).
                Regex::from_ast(seek_approx(&ast)).ok().and_then(|approx| {
                    if !approx.required.is_empty()
                        || approx.prefix.len() >= 2
                        || approx.first_candidate
                    {
                        Some(Box::new(approx))
                    } else {
                        None
                    }
                })
            } else {
                None
            };
            (bt, anchor, seek)
        } else {
            (None, None, None)
        };
        let first_candidate = match &first {
            Some(c) => {
                let mut bits = 0u32;
                let mut rare = true;
                for b in 0..=255u8 {
                    if class_has(c, b) {
                        bits += 1;
                        if super::byte_rarity(b) > 40 {
                            rare = false;
                        }
                    }
                }
                bits <= 32 && rare
            }
            None => false,
        };
        Ok(Regex {
            prog,
            start,
            prefix,
            required,
            req_off: (req_min, req_max),
            first_tables: first.as_ref().map(class_tables),
            first,
            alt_literals,
            anchored,
            byte_class,
            n_classes,
            dfa_ok,
            has_assert,
            first_candidate,
            plan,
            prefix_tail,
            looks: compiler.looks,
            bt,
            anchor,
            seek,
            n_groups,
        })
    }

    /// Lookaround test at `pos`: lookahead anchored at `pos`;
    /// lookbehind matching some substring ending exactly at
    /// `pos` with length in its bounded width range.
    fn look_ok(&self, hay: &[u8], pos: usize, positive: bool, kind: LookKind) -> bool {
        let holds = match kind {
            LookKind::Ahead => self.matches_at(hay, pos),
            LookKind::Behind(min, max) => {
                if pos < min {
                    false
                } else if min == max {
                    // Fixed width: the only possible start, and
                    // every match of the inner pattern consumes
                    // exactly `max` bytes, so an anchored match
                    // there ends exactly at `pos`.
                    self.matches_at(hay, pos - max)
                } else {
                    (pos.saturating_sub(max)..=pos - min)
                        .any(|start| self.matches_ending_at(hay, start, pos))
                }
            }
        };
        holds == positive
    }

    /// Some match anchored at `start` ends exactly at `target`
    /// (any path, not just the priority-first end: `a|ab` ending
    /// at 2 in `ab`). Pike simulation without Match truncation,
    /// so lower-priority threads keep going past an early Match.
    fn matches_ending_at(&self, hay: &[u8], start: usize, target: usize) -> bool {
        if self.bt.is_some() {
            return self
                .bt_anchored(hay, start, Some(target), &mut BtScratch::new())
                .is_some();
        }
        if let Some(plan) = &self.plan {
            match plan_match(plan, hay, start) {
                Ok(None) => return false,
                Ok(Some(end)) if end == target => return true,
                // A priority-first end elsewhere does not rule out
                // another path ending at `target`: check exactly.
                _ => {}
            }
        }
        let mut vm = Vm::new(&self.prog, &self.looks);
        vm.add_thread(self.start, hay, start);
        let mut pos = start;
        loop {
            if pos == target {
                return vm
                    .clist
                    .iter()
                    .any(|&pc| matches!(self.prog[pc], Inst::Match));
            }
            if pos > target || vm.clist.is_empty() {
                return false;
            }
            vm.step(hay, pos);
            pos += 1;
        }
    }

    /// Anchored match at `pos` (any end): the lookahead test.
    fn matches_at(&self, hay: &[u8], pos: usize) -> bool {
        if pos > hay.len() {
            return false;
        }
        if self.bt.is_some() {
            return self
                .bt_anchored(hay, pos, None, &mut BtScratch::new())
                .is_some();
        }
        if let Some(plan) = &self.plan {
            if let Ok(done) = plan_match(plan, hay, pos) {
                return done.is_some();
            }
        }
        let mut vm = Vm::new(&self.prog, &self.looks);
        match self.anchored_fast(hay, pos, &vm) {
            Ok(done) => done.is_some(),
            Err((pc, p)) => self.run_anchored_pike(hay, pc, p, &mut vm).is_some(),
        }
    }

    pub fn is_match(&self, haystack: &[u8]) -> bool {
        self.find_from(haystack, 0).is_some()
    }

    /// Leftmost-first match span `(start, end)`, byte offsets.
    pub fn find(&self, haystack: &[u8]) -> Option<(usize, usize)> {
        self.find_from(haystack, 0)
    }

    /// Number of capture groups in the pattern, excluding the
    /// whole match (group 0). Capture *extraction* is not yet
    /// exposed; groups currently serve backreferences.
    pub fn captures_len(&self) -> usize {
        self.n_groups + 1
    }

    /// Iterator over non-overlapping match spans, left to
    /// right. Empty matches advance by one byte (the empty
    /// match at end-of-input is yielded once), matching
    /// `count`'s semantics.
    pub fn find_iter<'r, 'h>(&'r self, haystack: &'h [u8]) -> FindIter<'r, 'h> {
        FindIter {
            re: self,
            haystack,
            pos: 0,
            done: false,
        }
    }

    /// Split `haystack` on matches, returning the pieces
    /// between them (empty pieces included, as in the `regex`
    /// crate). An empty match splits between bytes.
    pub fn split<'h>(&self, haystack: &'h [u8]) -> Vec<&'h [u8]> {
        let mut out = Vec::new();
        let mut last = 0usize;
        for (s, e) in self.find_iter(haystack) {
            out.push(&haystack[last..s]);
            last = e;
            if e == s && e < haystack.len() {
                // Empty match: the byte at `e` starts the next
                // piece (find_iter already advanced past it
                // for searching, but it is not consumed).
                last = e;
            }
        }
        out.push(&haystack[last..]);
        out
    }

    /// Replace every match with `replacement`. `$0` / `${0}`
    /// expand to the whole match and `$$` to a literal `$`;
    /// any other `$` is literal (capture-group expansion
    /// arrives with capture extraction).
    pub fn replace_all(&self, haystack: &[u8], replacement: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(haystack.len());
        let mut last = 0usize;
        for (s, e) in self.find_iter(haystack) {
            out.extend_from_slice(&haystack[last..s]);
            let mut i = 0usize;
            while i < replacement.len() {
                if replacement[i] == b'$' && i + 1 < replacement.len() {
                    match replacement[i + 1] {
                        b'$' => {
                            out.push(b'$');
                            i += 2;
                            continue;
                        }
                        b'0' => {
                            out.extend_from_slice(&haystack[s..e]);
                            i += 2;
                            continue;
                        }
                        b'{' if replacement.get(i + 2) == Some(&b'0')
                            && replacement.get(i + 3) == Some(&b'}') =>
                        {
                            out.extend_from_slice(&haystack[s..e]);
                            i += 4;
                            continue;
                        }
                        _ => {}
                    }
                }
                out.push(replacement[i]);
                i += 1;
            }
            last = e;
        }
        out.extend_from_slice(&haystack[last..]);
        out
    }

    /// Number of non-overlapping matches (empty matches advance by
    /// one byte, as in common regex engines).
    pub fn count(&self, haystack: &[u8]) -> u64 {
        // Required literal absent: no match anywhere. Cheap when
        // present (first hit returns immediately); saves a full
        // candidate scan on no-match shapes like `(foo|bar)+qux`.
        if !self.required.is_empty()
            && self.required != self.prefix
            && !self.required_candidate()
            && !self.required_present(haystack)
        {
            return 0;
        }
        if !self.alt_literals.is_empty() {
            let pats: Vec<&[u8]> = self.alt_literals.iter().map(|l| l.as_slice()).collect();
            let mut n = 0u64;
            if super::for_each_multi_literal_span(haystack, &pats, false, &mut |_, _| {
                n += 1;
                true
            })
            .is_some()
            {
                return n;
            }
            // Fallback: SIMD first-byte scan, literals in order.
            let mut firsts: Class = [0; 4];
            for lit in &self.alt_literals {
                class_set(&mut firsts, lit[0]);
            }
            let tables = class_tables(&firsts);
            let mut n = 0u64;
            let mut pos = 0usize;
            while let Some(cand) = find_in_set(&firsts, &tables, haystack, pos) {
                let mut matched = None;
                for lit in &self.alt_literals {
                    if haystack[cand..].starts_with(lit) {
                        matched = Some(lit.len());
                        break;
                    }
                }
                match matched {
                    Some(len) => {
                        n += 1;
                        pos = cand + len;
                    }
                    None => pos = cand + 1,
                }
            }
            return n;
        }
        // Exact-literal pattern (`worker`): span count directly,
        // no anchored plan attempt per occurrence.
        if let Some(lit) = self.exact_literal() {
            let mut n = 0u64;
            if super::for_each_literal_span(haystack, lit, false, false, &mut |_, _| {
                n += 1;
                true
            })
            .is_some()
            {
                return n;
            }
            return super::count_substring(haystack, lit);
        }
        let mut vm = Vm::new(&self.prog, &self.looks);
        // Lazy DFA: prefix-tail (`status=\d+`, `INFO(?!…)`) and
        // required-literal+plan (`(?<=status=)\d+`) candidates are
        // resolved by the tail/plan interpreter and never touch
        // the DFA, but `Dfa::new` (16 closures + HashMap interning)
        // was paid on every `count()` call — the whole compile+
        // count race shape. The DFA is an optimization only:
        // anchored attempts fall back to Pike without it.
        let mut dfa =
            if self.prefix_tail.is_some() || (self.plan.is_some() && self.required_candidate()) {
                None
            } else {
                self.make_dfa()
            };
        if !self.anchored && self.prefix.len() >= 2 {
            // Single candidate pass (no per-match search restart).
            // Whole-buffer literal spans when the prefix cannot
            // overlap itself; per-candidate search otherwise.
            if Self::border_free(&self.prefix) {
                let mut n = 0u64;
                let mut next_allowed = 0usize;
                let streamed = super::for_each_literal_span(
                    haystack,
                    &self.prefix,
                    false,
                    false,
                    &mut |i, _| {
                        if i >= next_allowed {
                            if let Some(e) =
                                self.run_anchored_prefixed(haystack, i, &mut vm, &mut dfa)
                            {
                                n += 1;
                                next_allowed = if e > i { e } else { e + 1 };
                            }
                        }
                        true
                    },
                );
                if streamed.is_some() {
                    return n;
                }
            }
            let mut n = 0u64;
            let mut pos = 0usize;
            let mut next_allowed = 0usize;
            while let Some(i) = super::find_substring(haystack, &self.prefix, pos) {
                if i >= next_allowed {
                    if let Some(e) = self.run_anchored_prefixed(haystack, i, &mut vm, &mut dfa) {
                        n += 1;
                        next_allowed = if e > i { e } else { e + 1 };
                    }
                }
                pos = i + 1;
            }
            return n;
        }
        if !self.anchored && self.required_candidate() {
            // Single candidate pass over required-literal hits.
            let (min_off, max_off) = (self.req_off.0, self.req_off.1.unwrap());
            // Candidate starts for a required literal at `i`:
            // i-max_off ..= i-min_off (offsets may be negative
            // for a lookbehind literal, putting candidates
            // after the literal occurrence).
            let cand_range = |i: usize| {
                (
                    (i as isize - max_off).max(0) as usize,
                    (i as isize - min_off).max(0) as usize,
                )
            };
            if self.required.len() >= 2 && Self::border_free(&self.required) {
                let mut n = 0u64;
                let mut next_allowed = 0usize;
                let mut tried_up_to: Option<usize> = None;
                let streamed = super::for_each_literal_span(
                    haystack,
                    &self.required,
                    false,
                    false,
                    &mut |i, _| {
                        {
                            let (lo, hi) = cand_range(i);
                            for cand in lo..=hi {
                                if cand < next_allowed || tried_up_to.is_some_and(|t| cand <= t) {
                                    continue;
                                }
                                tried_up_to = Some(cand);
                                if let Some(e) =
                                    self.run_anchored(haystack, cand, &mut vm, &mut dfa)
                                {
                                    n += 1;
                                    next_allowed = if e > cand { e } else { e + 1 };
                                    break;
                                }
                            }
                        }
                        true
                    },
                );
                if streamed.is_some() {
                    return n;
                }
            }
            let mut n = 0u64;
            let mut pos = 0usize;
            let mut next_allowed = 0usize;
            let mut tried_up_to: Option<usize> = None;
            while let Some(i) = super::find_substring(haystack, &self.required, pos) {
                let (lo, hi) = cand_range(i);
                for cand in lo..=hi {
                    if cand < next_allowed || tried_up_to.is_some_and(|t| cand <= t) {
                        continue;
                    }
                    tried_up_to = Some(cand);
                    if let Some(e) = self.run_anchored(haystack, cand, &mut vm, &mut dfa) {
                        n += 1;
                        next_allowed = if e > cand { e } else { e + 1 };
                        break;
                    }
                }
                pos = i + 1;
            }
            return n;
        }
        if !self.anchored && self.run_prefix_literal().is_some() {
            // `<run><literal>...` (`(\w+)=(\d+)`): candidates are
            // literal occurrences shifted back to the run start,
            // instead of an attempt at every word in the buffer.
            let (run, lit) = self.run_prefix_literal().unwrap();
            let mut n = 0u64;
            let mut pos = 0usize;
            let mut next_allowed = 0usize;
            let mut tried: Option<usize> = None;
            while let Some(i) = super::find_substring(haystack, lit, pos) {
                let mut cand = i;
                while cand > next_allowed && class_has(&run.class, haystack[cand - 1]) {
                    cand -= 1;
                }
                if let Some(m) = run.max {
                    cand = cand.max(i.saturating_sub(m as usize));
                }
                if cand < i && tried != Some(cand) {
                    tried = Some(cand);
                    if let Some(e) = self.run_anchored(haystack, cand, &mut vm, &mut dfa) {
                        n += 1;
                        next_allowed = if e > cand { e } else { e + 1 };
                    }
                }
                pos = i + 1;
            }
            return n;
        }
        if !self.anchored && self.required.len() >= 2 && self.dot_prefix_plan() {
            // `.*<required>...`: a match starts at the beginning
            // of a line containing the required literal. Candidate
            // per such line instead of a general scan per match.
            let mut n = 0u64;
            let mut next_allowed = 0usize;
            let mut tried: Option<usize> = None;
            // One streaming pass over required-literal occurrences
            // instead of a substring search restart per line.
            let streamed = super::for_each_literal_span(
                haystack,
                &self.required,
                false,
                false,
                &mut |i, _| {
                    // Occurrence inside an already-matched span
                    // (e.g. `ms=` after `status=` on the same
                    // line): no new candidate from it.
                    if i < next_allowed {
                        return true;
                    }
                    let line_start = haystack[..i]
                        .iter()
                        .rposition(|&b| b == b'\n')
                        .map_or(0, |j| j + 1);
                    let cand = line_start.max(next_allowed);
                    if tried != Some(cand) && cand <= i {
                        tried = Some(cand);
                        if let Some(e) = self.run_anchored(haystack, cand, &mut vm, &mut dfa) {
                            n += 1;
                            next_allowed = if e > cand { e } else { e + 1 };
                        }
                    }
                    true
                },
            );
            if streamed.is_none() {
                let mut pos = 0usize;
                while let Some(i) = super::find_substring(haystack, &self.required, pos) {
                    let line_start = haystack[..i]
                        .iter()
                        .rposition(|&b| b == b'\n')
                        .map_or(0, |j| j + 1);
                    let cand = line_start.max(next_allowed);
                    if tried != Some(cand) && cand <= i {
                        tried = Some(cand);
                        if let Some(e) = self.run_anchored(haystack, cand, &mut vm, &mut dfa) {
                            n += 1;
                            next_allowed = if e > cand { e } else { e + 1 };
                        }
                    }
                    pos = i + 1;
                }
            }
            return n;
        }
        if !self.anchored && self.first_candidate {
            // Single candidate pass over rare first bytes.
            let (first, tables) = (self.first.unwrap(), self.first_tables.unwrap());
            let mut n = 0u64;
            scan_set_candidates(&first, &tables, haystack, 0, &mut |cand| match self
                .run_anchored(haystack, cand, &mut vm, &mut dfa)
            {
                Some(e) => {
                    n += 1;
                    if e > cand {
                        e
                    } else {
                        e + 1
                    }
                }
                None => cand + 1,
            });
            return n;
        }
        if !self.anchored && matches!(self.plan.as_deref(), Some([PlanItem::SeqRepeat { .. }])) {
            // Whole pattern is one sequence repeat: jump candidate
            // to candidate with the SIMD first-byte scan instead of
            // walking every first-set byte in a dense mask.
            if let (Some(first), Some(tables)) = (self.first, self.first_tables) {
                let plan = self.plan.as_deref().unwrap();
                let mut n = 0u64;
                let mut pos = 0usize;
                while let Some(cand) = find_in_set(&first, &tables, haystack, pos) {
                    match plan_match_items(plan, haystack, cand) {
                        Ok(Some(e)) => {
                            n += 1;
                            pos = if e > cand { e } else { e + 1 };
                        }
                        Ok(None) => pos = cand + 1,
                        Err(()) => match self.run_anchored(haystack, cand, &mut vm, &mut dfa) {
                            Some(e) => {
                                n += 1;
                                pos = if e > cand { e } else { e + 1 };
                            }
                            None => pos = cand + 1,
                        },
                    }
                }
                return n;
            }
        }
        if !self.anchored && self.plan.as_deref().is_some_and(plan_candidate_safe) {
            if let (Some(first), Some(tables)) = (self.first, self.first_tables) {
                // Dense-match single pass: SIMD first-byte candidates,
                // plan anchored attempt per candidate, continue from
                // the match end (no per-match search restart).
                let mut n = 0u64;
                let plan = self.plan.as_deref().unwrap();
                scan_set_candidates(&first, &tables, haystack, 0, &mut |cand| {
                    let attempt = match plan_match_items(plan, haystack, cand) {
                        Ok(done) => done,
                        Err(()) => self.run_anchored(haystack, cand, &mut vm, &mut dfa),
                    };
                    match attempt {
                        Some(e) => {
                            n += 1;
                            if e > cand {
                                e
                            } else {
                                e + 1
                            }
                        }
                        None => plan_fail_skip(plan, haystack, cand).unwrap_or(cand + 1),
                    }
                });
                return n;
            }
        }
        if self.bt.is_some() && !self.anchored {
            // Backreference count with no literal prefilter path
            // above: anchored candidate generation (required-
            // literal anchor / Seek / first-set scan), one
            // reused VM scratch for every attempt.
            return self.bt_search(haystack, 0, false, &mut vm.bt_scratch).0;
        }
        let mut n = 0u64;
        let mut pos = 0usize;
        while pos <= haystack.len() {
            match self.find_from_vm(haystack, pos, &mut vm, &mut dfa) {
                Some((s, e)) => {
                    n += 1;
                    pos = if e > s { e } else { e + 1 };
                }
                None => break,
            }
        }
        n
    }

    /// True when `pat` has no proper border (no prefix equals a
    /// suffix), so non-overlapping literal spans enumerate every
    /// occurrence — safe for candidate generation.
    fn border_free(pat: &[u8]) -> bool {
        (1..pat.len()).all(|k| pat[..k] != pat[pat.len() - k..])
    }

    /// Teddy multi-literal spans for literal alternation, when
    /// available (AVX2, <= 8 alternatives).
    fn alt_spans(&self, hay: &[u8], from: usize, first_only: bool) -> Option<Vec<(usize, usize)>> {
        let pats: Vec<&[u8]> = self.alt_literals.iter().map(|l| l.as_slice()).collect();
        super::find_multi_literal_spans(&hay[from.min(hay.len())..], &pats, false, first_only).map(
            |spans| {
                spans
                    .into_iter()
                    .map(|(a, b)| (a + from, b + from))
                    .collect()
            },
        )
    }

    /// The whole pattern is one literal (plan is a single `Lit`
    /// equal to the required prefix): searches are literal
    /// searches, no anchored attempt needed.
    fn exact_literal(&self) -> Option<&[u8]> {
        match self.plan.as_deref() {
            Some([PlanItem::Lit(lit)]) if !lit.is_empty() && lit == &self.prefix => Some(lit),
            _ => None,
        }
    }

    /// Required literal usable for candidate generation: bounded
    /// offset range, and either >= 2 bytes or a single rare byte
    /// (e.g. the `-` in a date pattern).
    fn required_candidate(&self) -> bool {
        if self.required.is_empty() {
            return false;
        }
        match self.req_off.1 {
            Some(max_off) => {
                max_off - self.req_off.0 <= 16
                    && max_off >= self.req_off.0
                    && (self.required.len() >= 2
                        || super::byte_rarity(self.required[0]) <= 60
                        // Exact offset (e.g. the space ending a
                        // lookbehind, `(?<=\d{2,3} )\w+`): each
                        // occurrence determines one candidate
                        // start, so even a common byte beats
                        // attempting at every first-set byte.
                        || max_off == self.req_off.0)
            }
            None => false,
        }
    }

    /// Plan starts with a greedy `.*` run: matches are line-scoped
    /// and start at a line beginning (for count candidates).
    fn dot_prefix_plan(&self) -> bool {
        matches!(
            self.plan.as_deref(),
            Some([PlanItem::Run(r), ..])
                if r.min == 0 && r.max.is_none() && r.greedy && r.class == dot_class()
        )
    }

    /// Plan shaped `<greedy run><literal>...` with the literal's
    /// first byte disjoint from the run class. Also `<run>` +
    /// exact-literal positive lookahead + zero-width rest
    /// (`\d+(?= ms=)`): candidates are literal occurrences
    /// shifted back to the run start, exactly as for a consumed
    /// literal, since the lookahead holds only at an occurrence.
    fn run_prefix_literal(&self) -> Option<(&RunSpec, &[u8])> {
        let items = self.plan.as_deref()?;
        let (r, lit): (&RunSpec, &[u8]) = match items {
            [PlanItem::Run(r), PlanItem::Lit(lit), ..] => (r, lit),
            [PlanItem::Run(r), PlanItem::Look(sub, true, LookKind::Ahead), rest @ ..]
                if rest
                    .iter()
                    .all(|it| matches!(it, PlanItem::Assert(_) | PlanItem::Look(..))) =>
            {
                match sub.plan.as_deref() {
                    Some([PlanItem::Lit(lit)]) => (r, lit),
                    _ => return None,
                }
            }
            _ => return None,
        };
        if r.min >= 1
            && r.greedy
            && !lit.is_empty()
            && !class_has(&r.class, lit[0])
            && r.class != dot_class()
        {
            Some((r, lit))
        } else {
            None
        }
    }

    /// Required literal occurs in `haystack`.
    fn required_present(&self, haystack: &[u8]) -> bool {
        // Search by the literal's rarest pair/triple via
        // find_substring, not its first byte: `qux` first-byte
        // memchr restarts on every `q` in "request"/"query",
        // while the `ux` pair is one absent scan.
        super::find_substring(haystack, &self.required, 0).is_some()
    }

    fn make_dfa(&self) -> Option<Dfa<'_>> {
        if self.dfa_ok {
            Some(Dfa::new(self))
        } else {
            None
        }
    }

    pub fn find_from(&self, haystack: &[u8], from: usize) -> Option<(usize, usize)> {
        let mut vm = Vm::new(&self.prog, &self.looks);
        // DFA setup is amortized over a long scan / many candidates;
        // for short haystacks the Pike VM fast paths are cheaper.
        // Alternation / exact-literal / prefix-tail / required+plan
        // searches never reach the DFA either (see `count`).
        let mut dfa = if haystack.len().saturating_sub(from) > 8192
            && self.alt_literals.is_empty()
            && self.exact_literal().is_none()
            && self.prefix_tail.is_none()
            && !(self.plan.is_some() && self.required_candidate())
        {
            self.make_dfa()
        } else {
            None
        };
        self.find_from_vm(haystack, from, &mut vm, &mut dfa)
    }

    fn find_from_vm(
        &self,
        haystack: &[u8],
        from: usize,
        vm: &mut Vm<'_>,
        dfa: &mut Option<Dfa<'_>>,
    ) -> Option<(usize, usize)> {
        if from > haystack.len() {
            return None;
        }
        if self.anchored {
            if from > 0 {
                return None;
            }
            return self.run_anchored(haystack, 0, vm, dfa).map(|e| (0, e));
        }
        if !self.alt_literals.is_empty() {
            if let Some(spans) = self.alt_spans(haystack, from, true) {
                return spans.into_iter().next();
            }
            let mut best: Option<(usize, usize)> = None;
            for lit in &self.alt_literals {
                if let Some(i) = super::find_substring(haystack, lit, from) {
                    let cand = (i, i + lit.len());
                    if best.map_or(true, |(bs, _)| cand.0 < bs) {
                        best = Some(cand);
                    }
                }
            }
            return best;
        }
        if let Some(lit) = self.exact_literal() {
            return super::find_substring(haystack, lit, from).map(|i| (i, i + lit.len()));
        }
        if self.prefix.len() >= 2 {
            let mut pos = from;
            while let Some(i) = super::find_substring(haystack, &self.prefix, pos) {
                if let Some(e) = self.run_anchored_prefixed(haystack, i, vm, dfa) {
                    return Some((i, e));
                }
                pos = i + 1;
            }
            return None;
        }
        // Required literal at a bounded offset: candidate starts are
        // literal occurrences shifted back by the offset range.
        if self.required_candidate() {
            let max_off = self.req_off.1.unwrap();
            // The required literal may sit before the match
            // (positive lookbehind): start searching far enough
            // back that a match at `from` is not missed.
            let mut pos = (from as isize + self.req_off.0).max(0) as usize;
            let mut tried_up_to: Option<usize> = None;
            while let Some(i) = super::find_substring(haystack, &self.required, pos) {
                let lo = ((i as isize - max_off).max(0) as usize).max(from);
                let hi = (i as isize - self.req_off.0).max(0) as usize;
                for cand in lo..=hi {
                    if tried_up_to.is_some_and(|t| cand <= t) {
                        continue;
                    }
                    tried_up_to = Some(cand);
                    if let Some(e) = self.run_anchored(haystack, cand, vm, dfa) {
                        return Some((cand, e));
                    }
                }
                pos = i + 1;
            }
            return None;
        }
        if !self.required.is_empty()
            && super::find_substring(
                haystack,
                &self.required,
                (from as isize + self.req_off.0).max(0) as usize,
            )
            .is_none()
        {
            return None;
        }
        // Rare first-byte-set candidates.
        if self.first_candidate {
            let (first, tables) = (self.first.unwrap(), self.first_tables.unwrap());
            let mut pos = from;
            while let Some(cand) = find_in_set(&first, &tables, haystack, pos) {
                if let Some(e) = self.run_anchored(haystack, cand, vm, dfa) {
                    return Some((cand, e));
                }
                pos = cand + 1;
            }
            return None;
        }
        if self.plan.as_deref().is_some_and(plan_candidate_safe) {
            if let (Some(first), Some(tables)) = (self.first, self.first_tables) {
                let mut pos = from;
                while let Some(cand) = find_in_set(&first, &tables, haystack, pos) {
                    if let Some(e) = self.run_anchored(haystack, cand, vm, dfa) {
                        return Some((cand, e));
                    }
                    pos = self
                        .plan
                        .as_deref()
                        .and_then(|plan| plan_fail_skip(plan, haystack, cand))
                        .unwrap_or(cand + 1);
                }
                return None;
            }
        }
        if self.bt.is_some() {
            // Backreference pattern with no usable literal
            // prefilter above: anchored candidate generation
            // (required-literal anchor / Seek / first-set scan).
            return self.bt_search(haystack, from, true, &mut vm.bt_scratch).1;
        }
        // General scan: lazy DFA when available (linear, one cached
        // transition per byte), Pike VM otherwise.
        if let Some(d) = dfa.as_mut() {
            match d.search(haystack, from) {
                Ok(found) => return found,
                Err(()) => *dfa = None, // state explosion: fall back
            }
        }
        if let Some(first) = &self.first {
            let tables = self.first_tables.unwrap();
            let mut pos = from;
            while let Some(cand) = find_in_set(first, &tables, haystack, pos) {
                if let Some(e) = self.run_anchored(haystack, cand, vm, dfa) {
                    return Some((cand, e));
                }
                pos = cand + 1;
            }
            return None;
        }
        self.run_search(haystack, from, vm)
    }

    /// Anchored match at `start`; returns match end if matched.
    /// Straight-line fast path first; on a split it cannot resolve
    /// alone, the lazy DFA continues from that instruction (Pike
    /// VM when the DFA is unavailable / overflows).
    fn run_anchored(
        &self,
        hay: &[u8],
        start: usize,
        vm: &mut Vm<'_>,
        dfa: &mut Option<Dfa<'_>>,
    ) -> Option<usize> {
        if self.bt.is_some() {
            return self.bt_anchored(hay, start, None, &mut vm.bt_scratch);
        }
        if let Some(plan) = &self.plan {
            // Step cap (Err) falls through to DFA/Pike.
            if let Ok(done) = plan_match(plan, hay, start) {
                return done;
            }
        }
        match self.anchored_fast(hay, start, vm) {
            Ok(done) => done,
            Err((pc, pos)) => {
                if let Some(d) = dfa.as_mut() {
                    match d.anchored_pc(hay, pos, pc) {
                        Ok(found) => return found,
                        Err(()) => *dfa = None,
                    }
                }
                self.run_anchored_pike(hay, pc, pos, vm)
            }
        }
    }

    /// Anchored attempt at a candidate where `self.prefix` is
    /// already verified: skip re-checking it in the plan.
    #[inline(always)]
    fn run_anchored_prefixed(
        &self,
        hay: &[u8],
        start: usize,
        vm: &mut Vm<'_>,
        dfa: &mut Option<Dfa<'_>>,
    ) -> Option<usize> {
        // Dense-candidate tail descriptor first (semantics are
        // the plan's: greedy run to its end, lazy to its
        // minimum, exact-literal lookahead by starts_with).
        if let Some(tail) = &self.prefix_tail {
            let (suffix, lit_len) = match tail {
                PrefixTail::Empty { suffix, lit_len }
                | PrefixTail::Run {
                    suffix, lit_len, ..
                }
                | PrefixTail::LookLit {
                    suffix, lit_len, ..
                } => (suffix, *lit_len),
            };
            let at = start + self.prefix.len();
            if !suffix.is_empty() && !hay[at.min(hay.len())..].starts_with(suffix) {
                return None;
            }
            let pos = start + lit_len;
            return match tail {
                PrefixTail::Empty { .. } => Some(pos),
                PrefixTail::Run { run: r, .. } => {
                    let cap = r.max.map(|m| m as usize).unwrap_or(usize::MAX);
                    let run = plan_run_len(
                        r.digit,
                        &r.class,
                        &r.neg_class,
                        &r.neg_tables,
                        hay,
                        pos,
                        cap,
                    );
                    if run < r.min as usize {
                        None
                    } else {
                        Some(pos + if r.greedy { run } else { r.min as usize })
                    }
                }
                PrefixTail::LookLit {
                    inner, positive, ..
                } => {
                    let holds = hay[pos.min(hay.len())..].starts_with(inner);
                    if holds == *positive {
                        Some(pos)
                    } else {
                        None
                    }
                }
            };
        }
        if let Some(plan) = &self.plan {
            let mut idx = 0usize;
            while let Some(PlanItem::Assert(a)) = plan.get(idx) {
                if !assert_ok_at(*a, hay, start) {
                    return None;
                }
                idx += 1;
            }
            if let Some(PlanItem::Lit(lit)) = plan.get(idx) {
                if lit.len() >= self.prefix.len() && lit.starts_with(&self.prefix) {
                    let suffix = &lit[self.prefix.len()..];
                    let at = start + self.prefix.len();
                    if !hay[at.min(hay.len())..].starts_with(suffix) {
                        return None;
                    }
                    if let Ok(done) = plan_match_items(&plan[idx + 1..], hay, start + lit.len()) {
                        return done;
                    }
                }
            }
        }
        self.run_anchored(hay, start, vm, dfa)
    }

    /// Single-thread fast path: straight line of classes and
    /// assertions, plus greedy class-star / lazy splits whose
    /// preferred outcome is Match. Ok(end) is final; Err((pc,pos))
    /// bails to DFA/Pike at a split needing thread parallelism.
    fn anchored_fast(
        &self,
        hay: &[u8],
        start: usize,
        vm: &Vm<'_>,
    ) -> Result<Option<usize>, (usize, usize)> {
        let mut pc = self.start;
        let mut pos = start;
        loop {
            loop {
                match &self.prog[pc] {
                    Inst::Jmp(to) => pc = *to,
                    Inst::Assert(a, to) => {
                        if vm.assert_ok(*a, hay, pos) {
                            pc = *to;
                        } else {
                            return Ok(None);
                        }
                    }
                    Inst::Look(idx, positive, kind, to) => {
                        if vm.looks[*idx].look_ok(hay, pos, *positive, *kind) {
                            pc = *to;
                        } else {
                            return Ok(None);
                        }
                    }
                    Inst::Match => return Ok(Some(pos)),
                    Inst::Class(..) => break,
                    Inst::Split(a, b) => {
                        // Greedy star of one class whose exit is
                        // Match (`\d+` tail): consume the whole
                        // run; no shorter end can win because
                        // Match is reachable at run end.
                        if let Inst::Class(c, to) = &self.prog[*a] {
                            if *to == pc && matches!(self.prog[*b], Inst::Match) {
                                while pos < hay.len() && class_has(c, hay[pos]) {
                                    pos += 1;
                                }
                                return Ok(Some(pos));
                            }
                        }
                        // Lazy star / optional whose preferred
                        // branch is Match: match ends here.
                        if matches!(self.prog[*a], Inst::Match) {
                            return Ok(Some(pos));
                        }
                        return Err((pc, pos));
                    }
                }
            }
            if let Inst::Class(c, to) = &self.prog[pc] {
                if pos < hay.len() && class_has(c, hay[pos]) {
                    pc = *to;
                    pos += 1;
                } else {
                    return Ok(None);
                }
            }
        }
    }

    /// Pike VM anchored continuation from instruction `pc` at
    /// `pos`; returns match end if matched.
    fn run_anchored_pike(
        &self,
        hay: &[u8],
        pc: usize,
        mut pos: usize,
        vm: &mut Vm<'_>,
    ) -> Option<usize> {
        vm.reset();
        vm.add_thread(pc, hay, pos);
        let mut matched: Option<usize> = None;
        loop {
            // Highest-priority Match thread cuts lower threads.
            if let Some(idx) = vm
                .clist
                .iter()
                .position(|&pc| matches!(self.prog[pc], Inst::Match))
            {
                matched = Some(pos);
                vm.clist.truncate(idx);
                if vm.clist.is_empty() {
                    break;
                }
            }
            if pos >= hay.len() || vm.clist.is_empty() {
                break;
            }
            vm.step(hay, pos);
            pos += 1;
        }
        matched
    }

    /// Unanchored Pike VM: inject a start thread at each position
    /// (lowest priority) until a match is found; then only
    /// higher-priority threads may extend it. Linear time.
    fn run_search(&self, hay: &[u8], from: usize, vm: &mut Vm<'_>) -> Option<(usize, usize)> {
        vm.reset();
        let mut matched: Option<(usize, usize)> = None;
        let mut pos = from;
        loop {
            if matched.is_none() {
                vm.add_thread_from(self.start, hay, pos, pos);
            }
            if let Some(idx) = vm
                .clist
                .iter()
                .position(|&pc| matches!(self.prog[pc], Inst::Match))
            {
                let s = vm.starts[idx];
                matched = Some((s, pos));
                vm.clist.truncate(idx);
                vm.starts.truncate(idx);
                if vm.clist.is_empty() {
                    break;
                }
            }
            if pos >= hay.len() {
                break;
            }
            if vm.clist.is_empty() && matched.is_some() {
                break;
            }
            vm.step(hay, pos);
            pos += 1;
        }
        matched
    }
}

// ---- Bounded backtracking matcher (backreference patterns) --------
//
// The AST is compiled once to flat bytecode (`BtProg`) and run
// by an explicit-stack VM: no `dyn FnMut` continuations, no
// recursion, and no allocation per anchored attempt once the
// caller-owned `BtScratch` (choice stack, trail, capture slots,
// run-end arena) has warmed up — count/find loops reuse one
// scratch for every candidate. Capture/counter writes are
// undone through the trail on backtrack, so priority order
// (alternation, greedy/lazy) matches the old continuation
// matcher and the Pike VM exactly.
//
// Superinstructions: a class run followed by fixed template
// text (literal bytes and/or already-captured backreferences)
// compiles to one `Run` that jumps between template
// occurrences instead of trying every run length, and
// `<capture class-run><literal><backref to that capture>`
// fuses capture+literal+backref check into the same `Run`.
//
// Bounds (documented in the module header): a step budget per
// anchored attempt and a choice-stack cap. Exceeding either
// fails the attempt.

/// One bytecode instruction; `next` fields are explicit so the
/// compiler can patch outs like the NFA compiler.
#[derive(Debug, Clone)]
enum BtInst {
    Class(Class, usize),
    Lit(Vec<u8>, usize),
    Assert(Assert, usize),
    Look(usize, bool, LookKind, usize),
    /// Capture slot write: slot `2*idx` = start, `2*idx+1` = end.
    Save(usize, usize),
    Backref(usize, usize),
    Split(usize, usize),
    Jmp(usize),
    Run(Box<BtRun>, usize),
    CounterInit(usize, usize),
    SetRegPos(usize, usize),
    RepeatHead {
        reg: usize,
        min: u32,
        max: Option<u32>,
        greedy: bool,
        body: usize,
        exit: usize,
    },
    IterEnd {
        reg: usize,
        iter_reg: usize,
        head: usize,
        exit: usize,
    },
    Match,
}

#[derive(Debug, Clone)]
enum TemplateSeg {
    Lit(Vec<u8>),
    Backref(usize),
}

/// Class-run superinstruction. `template` empty = plain run
/// (try lengths in priority order). Non-empty = run must end
/// where the template occurs. `cap` set = the run is captured
/// into that group and the template (literal bytes only) is
/// followed by a backreference to it, checked in-instruction.
#[derive(Debug, Clone)]
struct BtRun {
    class: Class,
    neg_class: Class,
    neg_tables: ([u8; 32], [u8; 32]),
    min: u32,
    max: Option<u32>,
    greedy: bool,
    template: Vec<TemplateSeg>,
    /// Capture group the run itself sets to `(pos, run_end)`
    /// (a `Save` after the run would wrongly include the
    /// template bytes in the capture).
    cap: Option<usize>,
    /// Template is followed by a backreference to `cap`,
    /// checked in-instruction after the template.
    cap_backref: bool,
}

#[derive(Debug, Clone)]
struct BtProg {
    insts: Vec<BtInst>,
    entry: usize,
    looks: Vec<Regex>,
    n_regs: usize,
    n_slots: usize,
}

struct BtCompiler {
    insts: Vec<BtInst>,
    looks: Vec<Regex>,
    n_regs: usize,
}

impl BtCompiler {
    fn emit(&mut self, inst: BtInst) -> usize {
        self.insts.push(inst);
        self.insts.len() - 1
    }

    fn patch(&mut self, pc: usize, to: usize) {
        match &mut self.insts[pc] {
            BtInst::Class(_, n)
            | BtInst::Lit(_, n)
            | BtInst::Assert(_, n)
            | BtInst::Look(_, _, _, n)
            | BtInst::Save(_, n)
            | BtInst::Backref(_, n)
            | BtInst::Jmp(n)
            | BtInst::Run(_, n)
            | BtInst::CounterInit(_, n)
            | BtInst::SetRegPos(_, n) => *n = to,
            BtInst::Split(a, b) => {
                if *a == usize::MAX {
                    *a = to;
                }
                if *b == usize::MAX {
                    *b = to;
                }
            }
            BtInst::RepeatHead { exit, .. } | BtInst::IterEnd { exit, .. } => *exit = to,
            BtInst::Match => {}
        }
    }

    fn patch_outs(&mut self, outs: &[usize], to: usize) {
        for &pc in outs {
            self.patch(pc, to);
        }
    }

    /// Compile `ast`; returns (entry pc, out pcs to patch).
    fn compile(&mut self, ast: &Ast) -> Result<(usize, Vec<usize>), RegexError> {
        if self.insts.len() > 200_000 {
            return Err(RegexError {
                message: "compiled program too large",
                offset: 0,
            });
        }
        match ast {
            Ast::Empty => {
                let pc = self.emit(BtInst::Jmp(usize::MAX));
                Ok((pc, vec![pc]))
            }
            Ast::Class(c) => {
                let pc = self.emit(BtInst::Class(*c, usize::MAX));
                Ok((pc, vec![pc]))
            }
            Ast::Assert(a) => {
                let pc = self.emit(BtInst::Assert(*a, usize::MAX));
                Ok((pc, vec![pc]))
            }
            Ast::Look {
                node,
                positive,
                kind,
            } => {
                // Inner pattern has no backreference (parser
                // rule), so this cannot recurse into the VM.
                let sub = Regex::from_ast((**node).clone())?;
                let idx = self.looks.len();
                self.looks.push(sub);
                let pc = self.emit(BtInst::Look(idx, *positive, *kind, usize::MAX));
                Ok((pc, vec![pc]))
            }
            Ast::Backref(idx) => {
                let pc = self.emit(BtInst::Backref(*idx, usize::MAX));
                Ok((pc, vec![pc]))
            }
            Ast::Capture { idx, node } => {
                let (start, outs) = self.compile(node)?;
                let save_end = self.emit(BtInst::Save(2 * idx + 1, usize::MAX));
                self.patch_outs(&outs, save_end);
                let save_start = self.emit(BtInst::Save(2 * idx, start));
                Ok((save_start, vec![save_end]))
            }
            Ast::Alt(alts) => {
                let mut outs = Vec::new();
                let mut start = None;
                let mut prev_split: Option<usize> = None;
                for (i, alt) in alts.iter().enumerate() {
                    let (s, o) = self.compile(alt)?;
                    outs.extend(o);
                    if i == 0 {
                        start = Some(s);
                    }
                    if let Some(ps) = prev_split {
                        if i + 1 < alts.len() {
                            let sp = self.emit(BtInst::Split(s, usize::MAX));
                            if let BtInst::Split(_, b) = &mut self.insts[ps] {
                                *b = sp;
                            }
                            prev_split = Some(sp);
                            continue;
                        } else if let BtInst::Split(_, b) = &mut self.insts[ps] {
                            *b = s;
                        }
                    }
                    if i + 1 < alts.len() && prev_split.is_none() {
                        let sp = self.emit(BtInst::Split(s, usize::MAX));
                        start = Some(sp);
                        prev_split = Some(sp);
                    }
                }
                Ok((start.unwrap(), outs))
            }
            Ast::Concat(items) => self.compile_concat(items),
            Ast::Repeat {
                node,
                min,
                max,
                greedy,
            } => match node.as_ref() {
                Ast::Class(c) => {
                    let pc = self.emit(BtInst::Run(
                        Box::new(make_bt_run(
                            *c,
                            *min,
                            *max,
                            *greedy,
                            Vec::new(),
                            None,
                            false,
                        )),
                        usize::MAX,
                    ));
                    Ok((pc, vec![pc]))
                }
                _ => {
                    let reg = self.n_regs;
                    let iter_reg = self.n_regs + 1;
                    self.n_regs += 2;
                    let (body, body_outs) = self.compile(node)?;
                    let iter_end = self.emit(BtInst::IterEnd {
                        reg,
                        iter_reg,
                        head: usize::MAX,
                        exit: usize::MAX,
                    });
                    self.patch_outs(&body_outs, iter_end);
                    let set_pos = self.emit(BtInst::SetRegPos(iter_reg, body));
                    let head = self.emit(BtInst::RepeatHead {
                        reg,
                        min: *min,
                        max: *max,
                        greedy: *greedy,
                        body: set_pos,
                        exit: usize::MAX,
                    });
                    if let BtInst::IterEnd { head: h, .. } = &mut self.insts[iter_end] {
                        *h = head;
                    }
                    let init = self.emit(BtInst::CounterInit(reg, head));
                    Ok((init, vec![head, iter_end]))
                }
            },
        }
    }

    /// Concat with superinstruction fusion: literal merging,
    /// class-run + template, and capture-run + literal +
    /// backref-to-capture.
    fn compile_concat(&mut self, items: &[Ast]) -> Result<(usize, Vec<usize>), RegexError> {
        // (class, min, max, greedy, capture index)
        type RunShape<'c> = (&'c Class, u32, Option<u32>, bool, Option<usize>);
        fn run_shape(ast: &Ast) -> Option<RunShape<'_>> {
            match ast {
                Ast::Repeat {
                    node,
                    min,
                    max,
                    greedy,
                } => match node.as_ref() {
                    Ast::Class(c) => Some((c, *min, *max, *greedy, None)),
                    _ => None,
                },
                Ast::Capture { idx, node } => match node.as_ref() {
                    Ast::Repeat {
                        node,
                        min,
                        max,
                        greedy,
                    } => match node.as_ref() {
                        Ast::Class(c) => Some((c, *min, *max, *greedy, Some(*idx))),
                        _ => None,
                    },
                    _ => None,
                },
                _ => None,
            }
        }

        let mut start: Option<usize> = None;
        let mut outs: Vec<usize> = Vec::new();
        let mut i = 0usize;
        while i < items.len() {
            let (unit_start, unit_outs, consumed) =
                if let Some((c, min, max, greedy, cap_idx)) = run_shape(&items[i]) {
                    // Template: following literal bytes and
                    // backreferences to groups other than the run's
                    // own capture (fixed text once caps are set).
                    let mut segs: Vec<TemplateSeg> = Vec::new();
                    let mut template_len = 0usize;
                    let mut j = i + 1;
                    while j < items.len() && template_len <= 256 {
                        match &items[j] {
                            Ast::Class(cc) => match class_is_single(cc) {
                                Some(b) => {
                                    match segs.last_mut() {
                                        Some(TemplateSeg::Lit(bytes)) => bytes.push(b),
                                        _ => segs.push(TemplateSeg::Lit(vec![b])),
                                    }
                                    template_len += 1;
                                    j += 1;
                                }
                                None => break,
                            },
                            Ast::Backref(idx) if Some(*idx) != cap_idx => {
                                segs.push(TemplateSeg::Backref(*idx));
                                j += 1;
                            }
                            _ => break,
                        }
                    }
                    // `<capture run><literal><backref to capture>`:
                    // fuse the backref check into the Run.
                    let fused_cap = cap_idx.filter(|cap| {
                        matches!(segs.as_slice(), [TemplateSeg::Lit(_)])
                            && matches!(items.get(j), Some(Ast::Backref(idx)) if idx == cap)
                    });
                    if let Some(cap) = fused_cap {
                        let pc = self.emit(BtInst::Run(
                            Box::new(make_bt_run(*c, min, max, greedy, segs, Some(cap), true)),
                            usize::MAX,
                        ));
                        (pc, vec![pc], j + 1 - i)
                    } else if !segs.is_empty() {
                        let pc = self.emit(BtInst::Run(
                            Box::new(make_bt_run(*c, min, max, greedy, segs, cap_idx, false)),
                            usize::MAX,
                        ));
                        (pc, vec![pc], j - i)
                    } else {
                        let pc = self.emit(BtInst::Run(
                            Box::new(make_bt_run(
                                *c,
                                min,
                                max,
                                greedy,
                                Vec::new(),
                                cap_idx,
                                false,
                            )),
                            usize::MAX,
                        ));
                        (pc, vec![pc], 1)
                    }
                } else if matches!(&items[i], Ast::Class(c) if class_is_single(c).is_some()) {
                    // Merge a literal byte run into one Lit.
                    let mut bytes = Vec::new();
                    let mut j = i;
                    while j < items.len() {
                        match &items[j] {
                            Ast::Class(c) => match class_is_single(c) {
                                Some(b) => {
                                    bytes.push(b);
                                    j += 1;
                                }
                                None => break,
                            },
                            _ => break,
                        }
                    }
                    let pc = self.emit(BtInst::Lit(bytes, usize::MAX));
                    (pc, vec![pc], j - i)
                } else {
                    let (s, o) = self.compile(&items[i])?;
                    (s, o, 1)
                };
            if start.is_none() {
                start = Some(unit_start);
            } else {
                self.patch_outs(&outs, unit_start);
            }
            outs = unit_outs;
            i += consumed;
        }
        match start {
            Some(s) => Ok((s, outs)),
            None => {
                let pc = self.emit(BtInst::Jmp(usize::MAX));
                Ok((pc, vec![pc]))
            }
        }
    }
}

fn make_bt_run(
    class: Class,
    min: u32,
    max: Option<u32>,
    greedy: bool,
    template: Vec<TemplateSeg>,
    cap: Option<usize>,
    cap_backref: bool,
) -> BtRun {
    let neg_class = neg(class);
    BtRun {
        neg_tables: class_tables(&neg_class),
        class,
        neg_class,
        min,
        max,
        greedy,
        template,
        cap,
        cap_backref,
    }
}

impl BtProg {
    fn compile(ast: &Ast, n_groups: usize) -> Result<BtProg, RegexError> {
        let mut compiler = BtCompiler {
            insts: Vec::new(),
            looks: Vec::new(),
            n_regs: 0,
        };
        let (entry, outs) = compiler.compile(ast)?;
        let m = compiler.emit(BtInst::Match);
        compiler.patch_outs(&outs, m);
        Ok(BtProg {
            insts: compiler.insts,
            entry,
            looks: compiler.looks,
            n_regs: compiler.n_regs,
            n_slots: 2 * (n_groups + 1),
        })
    }
}

/// Caller-owned VM scratch, reused across anchored attempts so
/// the hot candidate loops allocate nothing per attempt after
/// warm-up (capacities are retained across `clear`).
struct BtScratch {
    stack: Vec<BtChoice>,
    trail: Vec<BtTrail>,
    slots: Vec<Option<usize>>,
    regs: Vec<usize>,
    ends: Vec<usize>,
    template: Vec<u8>,
}

#[derive(Clone, Copy)]
struct BtChoice {
    pc: usize,
    pos: usize,
    trail_len: usize,
    aux1: usize,
    aux2: usize,
    aux3: usize,
    aux4: usize,
    run_resume: bool,
}

enum BtTrail {
    Slot(usize, Option<usize>),
    Reg(usize, usize),
}

/// Choice-stack cap per attempt (the old recursion-depth cap's
/// successor): exceeding it fails the attempt, like the step
/// budget, rather than growing memory without bound.
const BT_MAX_CHOICES: usize = 1 << 20;

impl BtScratch {
    fn new() -> Self {
        BtScratch {
            stack: Vec::new(),
            trail: Vec::new(),
            slots: Vec::new(),
            regs: Vec::new(),
            ends: Vec::new(),
            template: Vec::new(),
        }
    }

    fn clear(&mut self, n_slots: usize, n_regs: usize) {
        self.stack.clear();
        self.trail.clear();
        self.ends.clear();
        self.slots.clear();
        self.slots.resize(n_slots, None);
        self.regs.clear();
        self.regs.resize(n_regs, 0);
    }

    fn undo(&mut self, trail_len: usize) {
        while self.trail.len() > trail_len {
            match self.trail.pop().unwrap() {
                BtTrail::Slot(slot, old) => self.slots[slot] = old,
                BtTrail::Reg(reg, old) => self.regs[reg] = old,
            }
        }
    }

    fn set_slot(&mut self, slot: usize, value: Option<usize>) {
        let old = self.slots[slot];
        self.trail.push(BtTrail::Slot(slot, old));
        self.slots[slot] = value;
    }

    fn set_reg(&mut self, reg: usize, value: usize) {
        let old = self.regs[reg];
        self.trail.push(BtTrail::Reg(reg, old));
        self.regs[reg] = value;
    }
}

impl Regex {
    /// Anchored backtracking attempt at `start` for
    /// backreference patterns. Step budget per attempt:
    /// `100_000 + 16 * remaining bytes` (see module docs).
    fn bt_anchored(
        &self,
        hay: &[u8],
        start: usize,
        target: Option<usize>,
        scratch: &mut BtScratch,
    ) -> Option<usize> {
        let prog = self.bt.as_ref()?;
        if start > hay.len() {
            return None;
        }
        scratch.clear(prog.n_slots, prog.n_regs);
        let limit = 100_000u64 + 16 * (hay.len() - start) as u64;
        let mut steps = 0u64;
        let mut pc = prog.entry;
        let mut pos = start;
        // Set when the current pc/pos came from a Run resume
        // choice: (aux1, aux2) describe the next alternative.
        let mut resume: Option<(usize, usize, usize, usize)> = None;
        'vm: loop {
            steps += 1;
            if steps > limit || scratch.stack.len() > BT_MAX_CHOICES {
                return None;
            }
            match &prog.insts[pc] {
                BtInst::Match => {
                    if target.map_or(true, |t| t == pos) {
                        return Some(pos);
                    }
                }
                BtInst::Class(c, next) => {
                    if pos < hay.len() && class_has(c, hay[pos]) {
                        pos += 1;
                        pc = *next;
                        continue 'vm;
                    }
                }
                BtInst::Lit(bytes, next) => {
                    if hay[pos..].starts_with(bytes) {
                        pos += bytes.len();
                        pc = *next;
                        continue 'vm;
                    }
                }
                BtInst::Assert(a, next) => {
                    if assert_ok_at(*a, hay, pos) {
                        pc = *next;
                        continue 'vm;
                    }
                }
                BtInst::Look(idx, positive, kind, next) => {
                    if prog.looks[*idx].look_ok(hay, pos, *positive, *kind) {
                        pc = *next;
                        continue 'vm;
                    }
                }
                BtInst::Save(slot, next) => {
                    scratch.set_slot(*slot, Some(pos));
                    pc = *next;
                    continue 'vm;
                }
                BtInst::Backref(idx, next) => {
                    // Group did not participate on this path:
                    // fail (PCRE/fancy-regex behaviour).
                    if let (Some(a), Some(b)) = (scratch.slots[2 * idx], scratch.slots[2 * idx + 1])
                    {
                        let text = &hay[a..b];
                        steps += text.len() as u64;
                        if hay[pos..].starts_with(text) {
                            pos += text.len();
                            pc = *next;
                            continue 'vm;
                        }
                    }
                }
                BtInst::Split(a, b) => {
                    scratch.stack.push(BtChoice {
                        pc: *b,
                        pos,
                        trail_len: scratch.trail.len(),
                        aux1: 0,
                        aux2: 0,
                        aux3: 0,
                        aux4: 0,
                        run_resume: false,
                    });
                    pc = *a;
                    continue 'vm;
                }
                BtInst::Jmp(to) => {
                    pc = *to;
                    continue 'vm;
                }
                BtInst::CounterInit(reg, next) => {
                    scratch.set_reg(*reg, 0);
                    pc = *next;
                    continue 'vm;
                }
                BtInst::SetRegPos(reg, next) => {
                    scratch.set_reg(*reg, pos);
                    pc = *next;
                    continue 'vm;
                }
                BtInst::RepeatHead {
                    reg,
                    min,
                    max,
                    greedy,
                    body,
                    exit,
                } => {
                    let count = scratch.regs[*reg] as u32;
                    if max.map_or(false, |m| count >= m) {
                        pc = *exit;
                    } else if count < *min {
                        pc = *body;
                    } else if *greedy {
                        scratch.stack.push(BtChoice {
                            pc: *exit,
                            pos,
                            trail_len: scratch.trail.len(),
                            aux1: 0,
                            aux2: 0,
                            aux3: 0,
                            aux4: 0,
                            run_resume: false,
                        });
                        pc = *body;
                    } else {
                        scratch.stack.push(BtChoice {
                            pc: *body,
                            pos,
                            trail_len: scratch.trail.len(),
                            aux1: 0,
                            aux2: 0,
                            aux3: 0,
                            aux4: 0,
                            run_resume: false,
                        });
                        pc = *exit;
                    }
                    continue 'vm;
                }
                BtInst::IterEnd {
                    reg,
                    iter_reg,
                    head,
                    exit,
                } => {
                    if pos == scratch.regs[*iter_reg] {
                        // Empty iteration: exit the repeat
                        // (further iterations would also be
                        // empty; they pad the count to `min`).
                        pc = *exit;
                    } else {
                        let count = scratch.regs[*reg];
                        scratch.set_reg(*reg, count + 1);
                        pc = *head;
                    }
                    continue 'vm;
                }
                BtInst::Run(run, next) => {
                    let (next, run) = (*next, run.as_ref());
                    match self.bt_run(run, next, pc, hay, pos, resume.take(), scratch, &mut steps) {
                        Some((new_pc, new_pos)) => {
                            pc = new_pc;
                            pos = new_pos;
                            continue 'vm;
                        }
                        None => {}
                    }
                }
            }
            // Backtrack to the most recent choice point.
            resume = None;
            let Some(choice) = scratch.stack.pop() else {
                return None;
            };
            scratch.undo(choice.trail_len);
            pc = choice.pc;
            pos = choice.pos;
            if choice.run_resume {
                resume = Some((choice.aux1, choice.aux2, choice.aux3, choice.aux4));
            }
        }
    }

    /// Execute a `Run` superinstruction fresh (`resume` None)
    /// or resumed at the next alternative. Returns the
    /// continuation (pc, pos), pushing a resume choice when
    /// further alternatives remain; `None` = backtrack.
    #[allow(clippy::too_many_arguments)]
    fn bt_run(
        &self,
        run: &BtRun,
        next: usize,
        run_pc: usize,
        hay: &[u8],
        pos: usize,
        resume: Option<(usize, usize, usize, usize)>,
        scratch: &mut BtScratch,
        steps: &mut u64,
    ) -> Option<(usize, usize)> {
        if run.template.is_empty() {
            // Plain run: lengths in priority order. Resume
            // aux1 = next length to try.
            let first_len = match resume {
                Some((next_len, _, _, _)) => next_len,
                None => {
                    let r = bt_class_run(run, hay, pos);
                    *steps += r as u64;
                    if (r as u32) < run.min {
                        return None;
                    }
                    if run.greedy {
                        r
                    } else {
                        run.min as usize
                    }
                }
            };
            let more = if run.greedy {
                (first_len as u32) > run.min
            } else {
                // Lazy: longer lengths remain while the class
                // continues (and max allows).
                let cap = run.max.map_or(usize::MAX, |m| m as usize);
                first_len < cap
                    && pos + first_len < hay.len()
                    && class_has(&run.class, hay[pos + first_len])
            };
            if more {
                scratch.stack.push(BtChoice {
                    pc: run_pc,
                    pos,
                    trail_len: scratch.trail.len(),
                    aux1: if run.greedy {
                        first_len - 1
                    } else {
                        first_len + 1
                    },
                    aux2: 0,
                    aux3: 0,
                    aux4: 0,
                    run_resume: true,
                });
            }
            if let Some(cap) = run.cap {
                scratch.set_slot(2 * cap, Some(pos));
                scratch.set_slot(2 * cap + 1, Some(pos + first_len));
            }
            return Some((next, pos + first_len));
        }

        // Template run: ends are template occurrences starting
        // in [pos+min, pos+run], stored in the scratch arena in
        // priority order. Resume aux = (arena base, next index).
        let (base, mut idx, seg_len, template_len) = match resume {
            Some((base, idx, seg_len, template_len)) => (base, idx, seg_len, template_len),
            None => {
                // Materialize the template (backreference
                // segments read current captures; an unset
                // capture means the template can never match).
                scratch.template.clear();
                for seg in &run.template {
                    match seg {
                        TemplateSeg::Lit(bytes) => scratch.template.extend_from_slice(bytes),
                        TemplateSeg::Backref(idx) => {
                            match (scratch.slots[2 * idx], scratch.slots[2 * idx + 1]) {
                                (Some(a), Some(b)) => {
                                    scratch.template.extend_from_slice(&hay[a..b])
                                }
                                _ => return None,
                            }
                        }
                    }
                }
                let r = bt_class_run(run, hay, pos);
                *steps += r as u64;
                if (r as u32) < run.min {
                    return None;
                }
                let base = scratch.ends.len();
                let lo = pos + run.min as usize;
                let hi = pos + r;
                // Bound the occurrence search to the run, as
                // the old matcher did: an occurrence starting
                // past `hi` cannot end this run.
                if hi - lo <= 64 {
                    // Small range (the common anchored case):
                    // direct check beats a substring-search
                    // restart per attempt.
                    for end in lo..=hi {
                        if hay[end..].starts_with(&scratch.template) {
                            scratch.ends.push(end);
                        }
                    }
                } else {
                    let bounded = &hay[..(hi + scratch.template.len()).min(hay.len())];
                    let mut at = lo;
                    while at <= hi {
                        match super::find_substring(bounded, &scratch.template, at) {
                            Some(i) if i <= hi => {
                                scratch.ends.push(i);
                                at = i + 1;
                            }
                            _ => break,
                        }
                    }
                }
                *steps += (scratch.ends.len() - base) as u64;
                if run.greedy {
                    scratch.ends[base..].reverse();
                }
                if scratch.ends.len() == base {
                    return None;
                }
                let seg_len = scratch.ends.len() - base;
                let template_len = scratch.template.len();
                (base, 0, seg_len, template_len)
            }
        };
        loop {
            let end = scratch.ends[base + idx];
            idx += 1;
            let has_more = idx < seg_len;
            if run.cap_backref {
                // Capture is the run text; the backreference
                // must match right after the literal.
                let cap = run.cap.unwrap();
                let text = &hay[pos..end];
                *steps += text.len() as u64;
                if hay[end + template_len..].starts_with(text) {
                    if has_more {
                        scratch.stack.push(BtChoice {
                            pc: run_pc,
                            pos,
                            trail_len: scratch.trail.len(),
                            aux1: base,
                            aux2: idx,
                            aux3: seg_len,
                            aux4: template_len,
                            run_resume: true,
                        });
                    }
                    scratch.set_slot(2 * cap, Some(pos));
                    scratch.set_slot(2 * cap + 1, Some(end));
                    return Some((next, end + template_len + text.len()));
                }
                if !has_more {
                    return None;
                }
                // else try the next end in-instruction.
            } else {
                if has_more {
                    scratch.stack.push(BtChoice {
                        pc: run_pc,
                        pos,
                        trail_len: scratch.trail.len(),
                        aux1: base,
                        aux2: idx,
                        aux3: seg_len,
                        aux4: template_len,
                        run_resume: true,
                    });
                }
                if let Some(cap) = run.cap {
                    scratch.set_slot(2 * cap, Some(pos));
                    scratch.set_slot(2 * cap + 1, Some(end));
                }
                return Some((next, end + template_len));
            }
        }
    }
}

/// Length of the class run at `pos`, capped by `run.max`.
/// Scalar for short runs, SIMD negated-class scan once the run
/// proves long.
fn bt_class_run(run: &BtRun, hay: &[u8], pos: usize) -> usize {
    let cap = run.max.map_or(usize::MAX, |m| m as usize);
    let mut n = 0usize;
    while n < cap && n < 32 && pos + n < hay.len() && class_has(&run.class, hay[pos + n]) {
        n += 1;
    }
    if n == 32 && n < cap && pos + n < hay.len() {
        match find_in_set(&run.neg_class, &run.neg_tables, hay, pos + n) {
            Some(stop) => n = (stop - pos).min(cap),
            None => n = (hay.len() - pos).min(cap),
        }
    }
    n
}

// ---- Generalized anchoring for backreference patterns ------------
//
// Required-literal anchoring at unbounded offset: when every
// match contains a literal whose offset from the match start
// is bounded below (and either bounded above or the prefix
// before it can only contain a proper subset of bytes), match
// starts are enumerated from literal occurrences instead of
// attempting at every first-set byte. For an occurrence at
// `e`, candidate starts form the interval
// `[max(e-max_off, barrier+1), e-min_off]` where `barrier` is
// the last byte before `e` outside the prefix byte set (the
// consumed prefix cannot cross it). Intervals are processed
// in ascending start order with a tried-up-to floor, so
// leftmost-first semantics are exact: candidate generation
// only needs to be a superset of true starts, in order, and
// the anchored VM decides each one. This is the shape that
// fixes `(\w+) \1`: anchor on the required space, candidates
// are suffix starts of the preceding word.
//
// When no such literal exists (prefix can contain any byte,
// e.g. `(\w+) .*repeat=\1`), a Seek-style fallback runs: the
// pattern with backreferences replaced by `.*` and lookaround
// dropped is a regular superset language; its leftmost match
// bounds where an actual match can start, and candidates in
// that window are attempted in order, then the search resumes
// past the approximation's end (fancy-regex's Seek idea).

#[derive(Debug, Clone)]
struct Anchor {
    lit: Vec<u8>,
    min_off: usize,
    max_off: Option<usize>,
    /// Bytes that can appear in the consumed prefix.
    prefix_bytes: Class,
    /// First-byte filter: a candidate at `cand` for a literal
    /// occurrence at `e` must satisfy
    /// `hay[cand + cand_off] == hay[e + lit_off]` (the capture
    /// run's first byte must equal the backreference's first
    /// byte). Only derived when the run class excludes the
    /// literal's first byte, so a candidate's literal
    /// occurrence is uniquely determined.
    eq_filter: Option<(usize, usize)>,
}

/// Union of bytes that can appear in a match of `ast`
/// (consumed bytes only; lookaround/assertions contribute
/// nothing, backreferences contribute everything).
fn ast_byte_union(ast: &Ast, out: &mut Class) {
    match ast {
        Ast::Empty | Ast::Assert(_) | Ast::Look { .. } => {}
        Ast::Class(c) => class_union(out, c),
        Ast::Backref(_) => *out = [!0; 4],
        Ast::Concat(items) | Ast::Alt(items) => {
            for it in items {
                ast_byte_union(it, out);
            }
        }
        Ast::Capture { node, .. } | Ast::Repeat { node, .. } => ast_byte_union(node, out),
    }
}

fn derive_anchor(ast: &Ast) -> Option<Anchor> {
    let items: &[Ast] = match ast {
        Ast::Concat(items) => items,
        Ast::Capture { node, .. } => match node.as_ref() {
            Ast::Concat(items) => items,
            _ => return None,
        },
        _ => return None,
    };
    fn exact_lit(ast: &Ast, out: &mut Vec<u8>) -> bool {
        match ast {
            Ast::Class(c) => match class_is_single(c) {
                Some(b) => {
                    out.push(b);
                    true
                }
                None => false,
            },
            Ast::Concat(items) => {
                let save = out.len();
                for it in items {
                    if !exact_lit(it, out) {
                        out.truncate(save);
                        return false;
                    }
                }
                true
            }
            Ast::Capture { node, .. } => exact_lit(node, out),
            Ast::Repeat { node, min, max, .. } if *max == Some(*min) && *min >= 1 => {
                let mut one = Vec::new();
                if exact_lit(node, &mut one) {
                    for _ in 0..*min {
                        out.extend_from_slice(&one);
                    }
                    true
                } else {
                    false
                }
            }
            Ast::Empty => true,
            _ => false,
        }
    }

    let mut best: Option<(i64, Anchor)> = None;
    let mut prefix_union: Class = [0; 4];
    let mut min_off = 0usize;
    let mut max_off: Option<usize> = Some(0);
    let mut i = 0usize;
    while i < items.len() {
        // Literal candidate starting at item i: a run of single
        // bytes, or one exact-literal item.
        let (lit, consumed) = {
            let mut bytes = Vec::new();
            let mut j = i;
            while j < items.len() {
                match &items[j] {
                    Ast::Class(c) => match class_is_single(c) {
                        Some(b) => {
                            bytes.push(b);
                            j += 1;
                        }
                        None => break,
                    },
                    _ => break,
                }
            }
            if !bytes.is_empty() {
                (bytes, j - i)
            } else {
                let mut bytes = Vec::new();
                if exact_lit(&items[i], &mut bytes) && bytes.len() >= 2 {
                    (bytes, 1)
                } else {
                    (Vec::new(), 0)
                }
            }
        };
        if !lit.is_empty() {
            let union_bits: u32 = prefix_union.iter().map(|w| w.count_ones()).sum();
            let eligible = max_off.is_some() || union_bits < 256;
            // A literal at exact offset 0 is the prefix path's
            // job; anchoring on it gains nothing.
            let useful = !(min_off == 0 && max_off == Some(0));
            if eligible && useful {
                // First-byte filter for
                // `<fixed?><capture class-run><lit><backref>`.
                let eq_filter = (|| {
                    let (cap, class) = match items.get(i.wrapping_sub(1)) {
                        Some(Ast::Capture { idx, node }) => match node.as_ref() {
                            Ast::Repeat { node, min, .. } if *min >= 1 => match node.as_ref() {
                                Ast::Class(c) if !class_has(c, lit[0]) => (*idx, c),
                                _ => return None,
                            },
                            _ => return None,
                        },
                        _ => return None,
                    };
                    let _ = class;
                    match items.get(i + consumed) {
                        Some(Ast::Backref(idx)) if *idx == cap => {}
                        _ => return None,
                    }
                    // Capture start offset from match start must
                    // be fixed.
                    let mut fixed = 0usize;
                    for it in &items[..i - 1] {
                        let (a, b) = ast_len(it);
                        if b != Some(a) {
                            return None;
                        }
                        fixed += a;
                    }
                    Some((fixed, lit.len()))
                })();
                let rarity: i64 = lit
                    .iter()
                    .map(|&b| (200 - super::byte_rarity(b)) as i64)
                    .sum();
                let score = lit.len() as i64 * 256
                    + rarity
                    + if eq_filter.is_some() { 512 } else { 0 }
                    + if max_off.is_some() { 128 } else { 0 };
                let anchor = Anchor {
                    lit,
                    min_off,
                    max_off,
                    prefix_bytes: prefix_union,
                    eq_filter,
                };
                if best.as_ref().map_or(true, |(s, _)| score > *s) {
                    best = Some((score, anchor));
                }
            }
        }
        // Advance the prefix past item i.
        ast_byte_union(&items[i], &mut prefix_union);
        let (a, b) = ast_len(&items[i]);
        min_off += a;
        max_off = match (max_off, b) {
            (Some(x), Some(y)) => Some(x + y),
            _ => None,
        };
        i += 1;
    }
    best.map(|(_, anchor)| anchor)
}

/// Regular approximation for Seek: backreferences become
/// `.*` (any bytes), lookaround is dropped. The language is a
/// superset of the original pattern's.
fn seek_approx(ast: &Ast) -> Ast {
    match ast {
        // Lazy star: same superset language, but the
        // approximation's leftmost-first match ends as early
        // as possible, bounding the candidate window. A greedy
        // star would make `(.)\1` approximate to `(.) .*`
        // matching to end-of-haystack every round.
        Ast::Backref(_) => Ast::Repeat {
            node: Box::new(Ast::Class([!0; 4])),
            min: 0,
            max: None,
            greedy: false,
        },
        Ast::Look { .. } => Ast::Empty,
        Ast::Concat(items) => Ast::Concat(items.iter().map(seek_approx).collect()),
        Ast::Alt(items) => Ast::Alt(items.iter().map(seek_approx).collect()),
        Ast::Capture { idx, node } => Ast::Capture {
            idx: *idx,
            node: Box::new(seek_approx(node)),
        },
        Ast::Repeat {
            node,
            min,
            max,
            greedy,
        } => Ast::Repeat {
            node: Box::new(seek_approx(node)),
            min: *min,
            max: *max,
            greedy: *greedy,
        },
        Ast::Empty | Ast::Class(_) | Ast::Assert(_) => ast.clone(),
    }
}

impl Regex {
    /// Backreference search/count with candidate generation:
    /// required-literal anchoring when available, Seek
    /// approximation otherwise, first-set scan as last resort.
    /// `first_only` returns the leftmost match; otherwise
    /// counts non-overlapping matches from `from`.
    fn bt_search(
        &self,
        hay: &[u8],
        from: usize,
        first_only: bool,
        scratch: &mut BtScratch,
    ) -> (u64, Option<(usize, usize)>) {
        if let Some(anchor) = &self.anchor {
            if !self.first_candidate {
                return self.anchor_scan(anchor, hay, from, first_only, scratch);
            }
        }
        if let Some(seek) = &self.seek {
            if !self.first_candidate {
                return self.seek_scan(seek, hay, from, first_only, scratch);
            }
        }
        // First-set candidate scan (streaming where possible).
        let mut n = 0u64;
        let mut found = None;
        match (&self.first, &self.first_tables) {
            (Some(first), Some(tables)) if !first_only => {
                scan_set_candidates(first, tables, hay, from, &mut |cand| match self
                    .bt_anchored(hay, cand, None, scratch)
                {
                    Some(e) => {
                        n += 1;
                        if e > cand {
                            e
                        } else {
                            e + 1
                        }
                    }
                    None => cand + 1,
                });
            }
            _ => {
                let mut pos = from;
                while pos <= hay.len() {
                    let cand = match (&self.first, &self.first_tables) {
                        (Some(first), Some(tables)) => match find_in_set(first, tables, hay, pos) {
                            Some(c) => c,
                            None => break,
                        },
                        _ => pos,
                    };
                    match self.bt_anchored(hay, cand, None, scratch) {
                        Some(e) => {
                            n += 1;
                            if found.is_none() {
                                found = Some((cand, e));
                            }
                            if first_only {
                                break;
                            }
                            pos = if e > cand { e } else { e + 1 };
                        }
                        None => pos = cand + 1,
                    }
                }
            }
        }
        (n, found)
    }

    fn anchor_scan(
        &self,
        anchor: &Anchor,
        hay: &[u8],
        from: usize,
        first_only: bool,
        scratch: &mut BtScratch,
    ) -> (u64, Option<(usize, usize)>) {
        struct State {
            n: u64,
            found: Option<(usize, usize)>,
            next_allowed: usize,
            tried_up_to: Option<usize>,
        }
        let mut state = State {
            n: 0,
            found: None,
            next_allowed: from,
            tried_up_to: None,
        };
        // Process one literal occurrence at `e`; false = stop.
        let process = |e: usize, state: &mut State, scratch: &mut BtScratch| -> bool {
            if e < anchor.min_off {
                return true;
            }
            let hi = e - anchor.min_off;
            if hi < state.next_allowed || state.tried_up_to.map_or(false, |t| hi <= t) {
                return true;
            }
            let floor = state
                .next_allowed
                .max(state.tried_up_to.map_or(from, |t| t + 1));
            let mut lo = floor;
            if let Some(mx) = anchor.max_off {
                lo = lo.max(e.saturating_sub(mx));
            }
            // Barrier: the consumed prefix cannot cross a byte
            // outside the prefix byte set. Walk back from `e`
            // to `lo` (total work is linear: the floor only
            // moves forward).
            let mut b = e;
            while b > lo && class_has(&anchor.prefix_bytes, hay[b - 1]) {
                b -= 1;
            }
            if b > lo {
                lo = b;
            }
            for cand in lo..=hi {
                state.tried_up_to = Some(cand);
                if let Some((cand_off, lit_off)) = anchor.eq_filter {
                    // Capture text is hay[cand+cand_off..e]; its
                    // first bytes must reappear after the literal.
                    // Checking up to 4 here is far cheaper than a
                    // VM attempt per suffix start.
                    let cap_len = e - (cand + cand_off);
                    let mut ok = true;
                    for j in 0..cap_len.min(4) {
                        if hay.get(e + lit_off + j) != Some(&hay[cand + cand_off + j]) {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        continue;
                    }
                }
                if let Some(end) = self.bt_anchored(hay, cand, None, scratch) {
                    state.n += 1;
                    if state.found.is_none() {
                        state.found = Some((cand, end));
                    }
                    state.next_allowed = if end > cand { end } else { end + 1 };
                    if first_only {
                        return false;
                    }
                    break;
                }
            }
            // Candidates <= hi are now attempted, filtered by a
            // uniquely-determined occurrence, or impossible for
            // any later occurrence too (barrier / max offset /
            // inside the match just found, which ends past hi).
            state.tried_up_to = Some(state.tried_up_to.map_or(hi, |t| t.max(hi)));
            true
        };
        let lit_pos = from + anchor.min_off;
        if anchor.lit.len() >= 2 && Self::border_free(&anchor.lit) {
            // Streaming occurrence scan (no per-occurrence
            // search restart). Border-free => non-overlapping
            // spans enumerate every occurrence.
            let mut stop = false;
            let streamed = super::for_each_literal_span_from(
                hay,
                &anchor.lit,
                lit_pos,
                false,
                false,
                &mut |e, _| {
                    if stop {
                        return false;
                    }
                    stop = !process(e, &mut state, scratch);
                    !stop
                },
            );
            if streamed.is_none() {
                let mut pos = lit_pos;
                while let Some(e) = super::find_substring(hay, &anchor.lit, pos) {
                    if !process(e, &mut state, scratch) {
                        break;
                    }
                    pos = e + 1;
                }
            }
        } else {
            let mut pos = lit_pos;
            while let Some(e) = super::find_substring(hay, &anchor.lit, pos) {
                if !process(e, &mut state, scratch) {
                    break;
                }
                pos = e + 1;
            }
        }
        (state.n, state.found)
    }

    fn seek_scan(
        &self,
        seek: &Regex,
        hay: &[u8],
        from: usize,
        first_only: bool,
        scratch: &mut BtScratch,
    ) -> (u64, Option<(usize, usize)>) {
        let mut n = 0u64;
        let mut found = None;
        let mut pos = from;
        // Reuse the approximation's VM/DFA across rounds:
        // rebuilding the DFA per round dominated dense-match
        // Seek scans.
        let mut vm = Vm::new(&seek.prog, &seek.looks);
        let mut dfa = seek.make_dfa();
        while pos <= hay.len() {
            // Leftmost approximation match: no actual match can
            // start before `s0`, and one starting in [s0, e0]
            // is attempted now; failing those, the next actual
            // start is past `e0`.
            let Some((s0, e0)) = seek.find_from_vm(hay, pos, &mut vm, &mut dfa) else {
                break;
            };
            let mut matched = false;
            for cand in s0..=e0.min(hay.len()) {
                if let Some(end) = self.bt_anchored(hay, cand, None, scratch) {
                    n += 1;
                    if found.is_none() {
                        found = Some((cand, end));
                    }
                    if first_only {
                        return (n, found);
                    }
                    pos = if end > cand { end } else { end + 1 };
                    matched = true;
                    break;
                }
            }
            if !matched {
                pos = e0 + 1;
            }
        }
        (n, found)
    }
}

// ---- Lazy DFA ------------------------------------------------------------
//
// Subset construction over priority-ordered Pike thread lists.
// A DFA state is the ordered list of class/match instructions the
// Pike VM would hold at a position; transitions are cached keyed
// by (state, byte equivalence class, assertion context, inject).
// Because thread order is preserved and a Match thread truncates
// the state to the threads above it, leftmost-first semantics are
// exact for alternation and lazy quantifiers too — this is the
// Pike VM with its per-byte work memoized, not a longest-match
// approximation. Unanchored search additionally propagates each
// thread's match-start tag through the cached transition's source
// map. State explosion is capped; on overflow callers fall back
// to the Pike VM.

const DFA_MAX_STATES: usize = 8192;

struct DfaState {
    pcs: Vec<usize>,
    match_idx: Option<usize>,
    trunc: Option<u32>, // state id of pcs[..match_idx]
    /// Lazily built SIMD skip tables per inject flag: bytes whose
    /// transition is NOT an identity self-loop. None = unknown,
    /// Some(None) = no benefit, Some(Some(..)) = tables + set.
    skip: [Option<Option<Box<DfaSkip>>>; 2],
}

/// SIMD skip data for one DFA state: bytes that are self-loops
/// with a fixed source map (tag propagation is then a no-op when
/// the runtime tag check passes).
struct DfaSkip {
    tables: ([u8; 32], [u8; 32]),
    set: Class,
    sources: Vec<i32>,
}

struct DfaTrans {
    next: u32,
    /// Per next-state thread: index into the current state's pcs,
    /// or -1 for a freshly injected start thread.
    sources: Vec<i32>,
}

struct Dfa<'r> {
    re: &'r Regex,
    states: Vec<DfaState>,
    ids: std::collections::HashMap<Vec<usize>, u32>,
    table: Vec<u32>, // state * stride + class * 32 + ctx * 2 + inject; 0 = unknown, else trans id + 1
    stride: usize,
    trans: Vec<DfaTrans>,
    match_idx_arr: Vec<i32>, // per state, -1 = no Match thread
    trans_next: Vec<u32>,
    trans_fast: Vec<i64>,       // fast_mask, -1 = none
    initial: [u32; 16],         // start closure per assertion context
    pc_initial: Vec<[i32; 16]>, // closure(pc) per ctx, -1 = unknown
    tags: Vec<usize>,
    next_tags: Vec<usize>,
    seen: Vec<u32>,
    epoch: u32,
    overflow: bool,
}

/// Assertion context at a position: bit0 at start, bit1 at end,
/// bit2 word byte before, bit3 word byte after.
fn ctx_at(hay: &[u8], pos: usize) -> u8 {
    (pos == 0) as u8
        | ((pos == hay.len()) as u8) << 1
        | ((pos > 0 && is_word(hay[pos - 1])) as u8) << 2
        | ((pos < hay.len() && is_word(hay[pos])) as u8) << 3
}

fn assert_ok_ctx(a: Assert, ctx: u8) -> bool {
    match a {
        Assert::StartText | Assert::StartLine => ctx & 1 != 0,
        Assert::EndText | Assert::EndLine => ctx & 2 != 0,
        Assert::WordB => (ctx & 4 != 0) != (ctx & 8 != 0),
        Assert::NotWordB => (ctx & 4 != 0) == (ctx & 8 != 0),
    }
}

impl<'r> Dfa<'r> {
    fn new(re: &'r Regex) -> Dfa<'r> {
        let stride = re.n_classes.max(1) * 32;
        let mut d = Dfa {
            re,
            states: Vec::new(),
            ids: std::collections::HashMap::new(),
            table: Vec::new(),
            stride,
            trans: Vec::new(),
            match_idx_arr: Vec::new(),
            trans_next: Vec::new(),
            trans_fast: Vec::new(),
            initial: [0; 16],
            pc_initial: vec![[-1; 16]; re.prog.len()],
            tags: Vec::new(),
            next_tags: Vec::new(),
            seen: vec![0; re.prog.len()],
            epoch: 0,
            overflow: false,
        };
        d.intern(Vec::new()); // state 0 = dead
        for ctx in 0..16u8 {
            let (pcs, _) = d.closure(&[(re.start, -1)], ctx);
            d.initial[ctx as usize] = d.intern(pcs);
        }
        d
    }

    fn intern(&mut self, pcs: Vec<usize>) -> u32 {
        if let Some(&id) = self.ids.get(&pcs) {
            return id;
        }
        if self.states.len() >= DFA_MAX_STATES {
            self.overflow = true;
            return 0;
        }
        let match_idx = pcs
            .iter()
            .position(|&pc| matches!(self.re.prog[pc], Inst::Match));
        let id = self.states.len() as u32;
        self.ids.insert(pcs.clone(), id);
        self.match_idx_arr
            .push(match_idx.map(|i| i as i32).unwrap_or(-1));
        self.states.push(DfaState {
            pcs,
            match_idx,
            trunc: None,
            skip: [None, None],
        });
        self.table.resize(self.states.len() * self.stride, 0);
        id
    }

    /// Epsilon closure of raw (pc, source) pairs in priority order.
    fn closure(&mut self, raw: &[(usize, i32)], ctx: u8) -> (Vec<usize>, Vec<i32>) {
        self.epoch += 1;
        if self.epoch == u32::MAX {
            self.seen.iter_mut().for_each(|s| *s = 0);
            self.epoch = 1;
        }
        let epoch = self.epoch;
        let mut pcs = Vec::new();
        let mut sources = Vec::new();
        let mut stack: Vec<(usize, i32)> = raw.iter().rev().copied().collect();
        while let Some((pc, src)) = stack.pop() {
            if self.seen[pc] == epoch {
                continue;
            }
            self.seen[pc] = epoch;
            match &self.re.prog[pc] {
                Inst::Jmp(to) => stack.push((*to, src)),
                Inst::Split(a, b) => {
                    stack.push((*b, src));
                    stack.push((*a, src));
                }
                Inst::Assert(a, to) => {
                    if assert_ok_ctx(*a, ctx) {
                        stack.push((*to, src));
                    }
                }
                // Unreachable: `dfa_ok` is false when the program
                // contains lookaround. Treated as dead defensively.
                Inst::Look(..) => {}
                Inst::Class(..) | Inst::Match => {
                    pcs.push(pc);
                    sources.push(src);
                }
            }
        }
        (pcs, sources)
    }

    fn truncated(&mut self, state: u32) -> u32 {
        if let Some(t) = self.states[state as usize].trunc {
            return t;
        }
        let mi = self.states[state as usize].match_idx.unwrap_or(0);
        let pcs = self.states[state as usize].pcs[..mi].to_vec();
        let t = self.intern(pcs);
        self.states[state as usize].trunc = Some(t);
        t
    }

    #[inline]
    fn ctx(&self, hay: &[u8], pos: usize) -> u8 {
        if self.re.has_assert {
            ctx_at(hay, pos)
        } else {
            0
        }
    }

    /// Cached transition id for (state, byte, next ctx, inject).
    #[inline]
    fn transition(&mut self, state: u32, byte: u8, ctx: u8, inject: bool) -> usize {
        let class = self.re.byte_class[byte as usize] as usize;
        let idx = state as usize * self.stride + class * 32 + ctx as usize * 2 + inject as usize;
        let cached = self.table[idx];
        if cached != 0 {
            return (cached - 1) as usize;
        }
        let mut raw: Vec<(usize, i32)> = Vec::new();
        for (i, &pc) in self.states[state as usize].pcs.iter().enumerate() {
            if let Inst::Class(c, to) = &self.re.prog[pc] {
                if class_has(c, byte) {
                    raw.push((*to, i as i32));
                }
            }
        }
        if inject {
            raw.push((self.re.start, -1));
        }
        let (pcs, sources) = self.closure(&raw, ctx);
        let next = self.intern(pcs);
        let fast_mask = if sources.len() <= 64
            && sources
                .iter()
                .enumerate()
                .all(|(i, &src)| src == i as i32 || src < 0)
        {
            let mut mask = 0u64;
            for (i, &src) in sources.iter().enumerate() {
                if src < 0 {
                    mask |= 1u64 << i;
                }
            }
            Some(mask)
        } else {
            None
        };
        let id = self.trans.len();
        self.trans_next.push(next);
        self.trans_fast
            .push(fast_mask.map(|m| m as i64).unwrap_or(-1));
        self.trans.push(DfaTrans { next, sources });
        let idx = state as usize * self.stride + class * 32 + ctx as usize * 2 + inject as usize;
        self.table[idx] = (id + 1) as u32;
        id
    }

    #[inline]
    fn transition_cached(&mut self, state: u32, byte: u8, ctx: u8, inject: bool) -> usize {
        let class = self.re.byte_class[byte as usize] as usize;
        let idx =
            state as usize * self.stride + (class << 5) + ((ctx as usize) << 1) + inject as usize;
        let cached = self.table[idx];
        if cached != 0 {
            (cached - 1) as usize
        } else {
            self.transition(state, byte, ctx, inject)
        }
    }

    /// Anchored longest-priority match end at `start`.
    /// Err(()) on state overflow (caller falls back to Pike VM).
    #[cfg(test)]
    fn anchored(&mut self, hay: &[u8], start: usize) -> Result<Option<usize>, ()> {
        let state = self.initial[self.ctx(hay, start) as usize];
        self.anchored_state(hay, start, state)
    }

    /// Anchored match continuing from instruction `pc` at `pos`
    /// (the straight-line fast path already consumed a prefix).
    fn anchored_pc(&mut self, hay: &[u8], pos: usize, pc: usize) -> Result<Option<usize>, ()> {
        let ctx = self.ctx(hay, pos);
        let cached = self.pc_initial[pc][ctx as usize];
        let state = if cached >= 0 {
            cached as u32
        } else {
            let (pcs, _) = self.closure(&[(pc, -1)], ctx);
            let id = self.intern(pcs);
            self.pc_initial[pc][ctx as usize] = id as i32;
            id
        };
        self.anchored_state(hay, pos, state)
    }

    fn anchored_state(
        &mut self,
        hay: &[u8],
        start: usize,
        mut state: u32,
    ) -> Result<Option<usize>, ()> {
        let mut pos = start;
        let mut matched = None;
        loop {
            if self.match_idx_arr[state as usize] >= 0 {
                matched = Some(pos);
                state = self.truncated(state);
                if state == 0 {
                    break;
                }
            }
            if pos >= hay.len() || state == 0 {
                break;
            }
            let t = self.transition_cached(state, hay[pos], self.ctx(hay, pos + 1), false);
            state = self.trans_next[t];
            pos += 1;
            if self.overflow {
                return Err(());
            }
        }
        Ok(matched)
    }

    /// Build (once) the skip tables for `state` under `inject`:
    /// the set of bytes that change anything. A byte is skippable
    /// when its transition is a self-loop whose source map is the
    /// same for every skippable byte and contains no injection
    /// source. Only for assertion-free patterns (constant ctx).
    fn skip_tables(&mut self, state: u32, inject: bool) -> Option<&DfaSkip> {
        if self.re.has_assert {
            return None;
        }
        if self.states[state as usize].skip[inject as usize].is_none() {
            let mut interesting: Class = [0; 4];
            let mut skip_sources: Option<Vec<i32>> = None;
            let mut uniform = true;
            for b in 0..=255u8 {
                let t = self.transition(state, b, 0, inject);
                let tr = &self.trans[t];
                let skippable = tr.next == state
                    && tr.sources.len() == self.states[state as usize].pcs.len()
                    && tr.sources.iter().all(|&src| src >= 0);
                if skippable {
                    match &skip_sources {
                        None => skip_sources = Some(tr.sources.clone()),
                        Some(prev) if *prev != tr.sources => uniform = false,
                        _ => {}
                    }
                } else {
                    class_set(&mut interesting, b);
                }
            }
            let bits: u32 = interesting.iter().map(|w| w.count_ones()).sum();
            let entry = if !uniform || bits == 0 || bits > 240 {
                None
            } else {
                skip_sources.map(|sources| {
                    Box::new(DfaSkip {
                        tables: class_tables(&interesting),
                        set: interesting,
                        sources,
                    })
                })
            };
            self.states[state as usize].skip[inject as usize] = Some(entry);
        }
        self.states[state as usize].skip[inject as usize]
            .as_ref()
            .unwrap()
            .as_deref()
    }

    /// Unanchored leftmost-first search at/after `from`, with
    /// start-thread injection until a match is recorded.
    fn search(&mut self, hay: &[u8], from: usize) -> Result<Option<(usize, usize)>, ()> {
        let mut state = self.initial[self.ctx(hay, from) as usize];
        let mut tags = std::mem::take(&mut self.tags);
        let mut next_tags = std::mem::take(&mut self.next_tags);
        tags.clear();
        tags.resize(self.states[state as usize].pcs.len(), from);
        let mut pos = from;
        let mut matched: Option<(usize, usize)> = None;
        let mut inject = true;
        loop {
            let mi = self.match_idx_arr[state as usize];
            if mi >= 0 {
                let mi = mi as usize;
                matched = Some((tags[mi], pos));
                state = self.truncated(state);
                tags.truncate(mi);
                inject = false;
                if state == 0 {
                    break;
                }
            }
            if pos >= hay.len() {
                break;
            }
            if state == 0 && !inject {
                break;
            }
            // SIMD skip over bytes that are self-loops in this
            // state with tag-invariant source maps (state, tags
            // and match status unchanged by consuming them).
            if hay.len() - pos >= 64 && self.states[state as usize].pcs.len() >= 2 {
                let skip_to = match self.skip_tables(state, inject) {
                    Some(skip)
                        if skip
                            .sources
                            .iter()
                            .enumerate()
                            .all(|(i, &src)| tags[src as usize] == tags[i]) =>
                    {
                        find_in_set(&skip.set, &skip.tables, hay, pos)
                    }
                    _ => Some(pos),
                };
                match skip_to {
                    Some(next_pos) if next_pos > pos => {
                        pos = next_pos;
                        continue;
                    }
                    None => {
                        pos = hay.len();
                        continue;
                    }
                    _ => {}
                }
            }
            let t = self.transition_cached(state, hay[pos], self.ctx(hay, pos + 1), inject);
            match self.trans_fast[t] {
                mask if mask >= 0 => {
                    let mask = mask as u64;
                    let n = self.trans[t].sources.len();
                    if tags.len() < n {
                        tags.resize(n, pos + 1);
                    } else {
                        tags.truncate(n);
                    }
                    let mut m = mask;
                    while m != 0 {
                        let bit = m.trailing_zeros() as usize;
                        m &= m - 1;
                        tags[bit] = pos + 1;
                    }
                }
                _ => {
                    next_tags.clear();
                    for &src in &self.trans[t].sources {
                        next_tags.push(if src < 0 { pos + 1 } else { tags[src as usize] });
                    }
                    std::mem::swap(&mut tags, &mut next_tags);
                }
            }
            state = self.trans_next[t];
            pos += 1;
            if self.overflow {
                self.tags = tags;
                self.next_tags = next_tags;
                return Err(());
            }
        }
        self.tags = tags;
        self.next_tags = next_tags;
        Ok(matched)
    }
}

struct Vm<'p> {
    prog: &'p [Inst],
    looks: &'p [Regex],
    clist: Vec<usize>,
    starts: Vec<usize>,
    nlist: Vec<usize>,
    nstarts: Vec<usize>,
    seen: Vec<u32>,
    epoch: u32,
    stack: Vec<usize>,
    /// Reused backtracking-VM scratch (backreference patterns).
    bt_scratch: BtScratch,
}

impl<'p> Vm<'p> {
    fn new(prog: &'p [Inst], looks: &'p [Regex]) -> Self {
        Vm {
            prog,
            looks,
            clist: Vec::new(),
            starts: Vec::new(),
            nlist: Vec::new(),
            nstarts: Vec::new(),
            // Lazy: prefix-tail/alternation counts never enter
            // the Pike VM, so don't allocate `seen` up front.
            seen: Vec::new(),
            epoch: 1,
            stack: Vec::new(),
            bt_scratch: BtScratch::new(),
        }
    }

    fn reset(&mut self) {
        self.clist.clear();
        self.starts.clear();
        self.nlist.clear();
        self.nstarts.clear();
        self.stack.clear();
        self.epoch += 1;
        if self.epoch == u32::MAX {
            self.seen.iter_mut().for_each(|s| *s = 0);
            self.epoch = 1;
        }
    }

    fn assert_ok(&self, a: Assert, hay: &[u8], pos: usize) -> bool {
        match a {
            Assert::StartText | Assert::StartLine => pos == 0,
            Assert::EndText => pos == hay.len(),
            Assert::EndLine => pos == hay.len(),
            Assert::WordB | Assert::NotWordB => {
                let before = pos > 0 && is_word(hay[pos - 1]);
                let after = pos < hay.len() && is_word(hay[pos]);
                (before != after) == (a == Assert::WordB)
            }
        }
    }

    /// Epsilon closure: add pc and everything reachable without
    /// consuming input, in priority order, to clist.
    fn add_thread(&mut self, pc: usize, hay: &[u8], pos: usize) {
        self.add_thread_from(pc, hay, pos, pos);
    }

    fn add_thread_from(&mut self, pc: usize, hay: &[u8], pos: usize, start: usize) {
        if self.seen.is_empty() {
            self.seen = vec![0; self.prog.len()];
        }
        // Iterative DFS preserving priority (push reversed).
        // Reused scratch stack: no allocation in the scan loop.
        let base = self.stack.len();
        self.stack.push(pc);
        while self.stack.len() > base {
            let pc = self.stack.pop().unwrap();
            if self.seen[pc] == self.epoch {
                continue;
            }
            self.seen[pc] = self.epoch;
            match &self.prog[pc] {
                Inst::Jmp(to) => self.stack.push(*to),
                Inst::Split(a, b) => {
                    self.stack.push(*b);
                    self.stack.push(*a);
                }
                Inst::Assert(a, to) => {
                    if self.assert_ok(*a, hay, pos) {
                        self.stack.push(*to);
                    }
                }
                Inst::Look(idx, positive, kind, to) => {
                    if self.looks[*idx].look_ok(hay, pos, *positive, *kind) {
                        self.stack.push(*to);
                    }
                }
                Inst::Class(..) | Inst::Match => {
                    self.clist.push(pc);
                    self.starts.push(start);
                }
            }
        }
    }

    /// Consume hay[pos]: build nlist from clist, swap.
    fn step(&mut self, hay: &[u8], pos: usize) {
        self.epoch += 1;
        if self.epoch == u32::MAX {
            self.seen.iter_mut().for_each(|s| *s = 0);
            self.epoch = 1;
        }
        let byte = hay[pos];
        // Build into nlist via a temporary swap of targets: reuse
        // add_thread_from by swapping clist<->nlist first.
        std::mem::swap(&mut self.clist, &mut self.nlist);
        std::mem::swap(&mut self.starts, &mut self.nstarts);
        self.clist.clear();
        self.starts.clear();
        // Iterate the old list by index (capacities are retained).
        for i in 0..self.nlist.len() {
            let pc = self.nlist[i];
            if let Inst::Class(c, to) = &self.prog[pc] {
                if class_has(c, byte) {
                    let (to, s) = (*to, self.nstarts[i]);
                    self.add_thread_from(to, hay, pos + 1, s);
                }
            }
        }
        self.nlist.clear();
        self.nstarts.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(pat: &str, hay: &[u8]) -> Option<(usize, usize)> {
        Regex::new(pat).unwrap().find(hay)
    }

    #[test]
    fn literals_and_dot() {
        assert_eq!(m("ERROR", b"xxERRORyy"), Some((2, 7)));
        assert_eq!(m("a.c", b"abc"), Some((0, 3)));
        assert_eq!(m("a.c", b"a\nc"), None);
        assert_eq!(m("", b"abc"), Some((0, 0)));
    }

    #[test]
    fn classes_and_escapes() {
        assert_eq!(m("[a-z]+", b"123abc456"), Some((3, 6)));
        assert_eq!(m("[^a-z]+", b"abc123"), Some((3, 6)));
        assert_eq!(m(r"\d+", b"ab123cd"), Some((2, 5)));
        assert_eq!(m(r"\D+", b"123ab"), Some((3, 5)));
        assert_eq!(m(r"\w+", b"  hi_1 !"), Some((2, 6)));
        assert_eq!(m(r"\s+", b"a \t b"), Some((1, 4)));
        assert_eq!(m(r"[\d.]+", b"x1.5y"), Some((1, 4)));
        assert_eq!(m("[]a]+", b"b]a]c"), Some((1, 4)));
        assert_eq!(m("[a-]+", b"ba-a"), Some((1, 4)));
        assert_eq!(m(r"a\.b", b"a.b"), Some((0, 3)));
        assert_eq!(m(r"a\.b", b"axb"), None);
    }

    #[test]
    fn quantifiers_greedy_lazy() {
        assert_eq!(m("a*", b"aaa"), Some((0, 3)));
        assert_eq!(m("a*?", b"aaa"), Some((0, 0)));
        assert_eq!(m("a+?", b"aaa"), Some((0, 1)));
        assert_eq!(m("<.*>", b"<a><b>"), Some((0, 6)));
        assert_eq!(m("<.*?>", b"<a><b>"), Some((0, 3)));
        assert_eq!(m("ab?c", b"ac"), Some((0, 2)));
        assert_eq!(m("a{2,3}", b"aaaa"), Some((0, 3)));
        assert_eq!(m("a{2,3}?", b"aaaa"), Some((0, 2)));
        assert_eq!(m("a{2}", b"a"), None);
        assert_eq!(m("a{2,}", b"aaaa"), Some((0, 4)));
        assert_eq!(m("(ab){2}", b"xababy"), Some((1, 5)));
        assert_eq!(m("a{0}", b"a"), Some((0, 0)));
    }

    #[test]
    fn alternation_groups() {
        assert_eq!(m("cat|dog", b"hotdog"), Some((3, 6)));
        assert_eq!(m("(foo|foobar)", b"foobar"), Some((0, 3))); // leftmost-first
        assert_eq!(m("(?:ab)+c", b"ababc"), Some((0, 5)));
        assert_eq!(m("a(b|c)d", b"acd"), Some((0, 3)));
        assert_eq!(m("(a|b|c)*d", b"abcabd"), Some((0, 6)));
        assert_eq!(m("x|", b"y"), Some((0, 0)));
    }

    #[test]
    fn anchors_boundaries() {
        assert_eq!(m("^abc", b"abcdef"), Some((0, 3)));
        assert_eq!(m("^abc", b"xabc"), None);
        assert_eq!(m("abc$", b"xabc"), Some((1, 4)));
        assert_eq!(m("abc$", b"abc\n"), None);
        assert_eq!(m(r"abc\z", b"abc\n"), None);
        assert_eq!(m(r"\bword\b", b"a word here"), Some((2, 6)));
        assert_eq!(m(r"\bword\b", b"swordfish"), None);
        assert_eq!(m(r"\Bord", b"word"), Some((1, 4)));
    }

    #[test]
    fn count_and_empty() {
        assert_eq!(Regex::new(r"\d+").unwrap().count(b"a1 b22 c333"), 3);
        assert_eq!(Regex::new("a*").unwrap().count(b"baa"), 3); // "", "aa", ""
        assert_eq!(Regex::new("ERROR").unwrap().count(b"ERROR ERROR"), 2);
        assert_eq!(Regex::new("zz").unwrap().count(b"abc"), 0);
    }

    #[test]
    fn no_catastrophic_backtracking() {
        // Classic exponential case for backtrackers; Pike VM is linear.
        let hay = vec![b'a'; 5_000];
        let re = Regex::new("(a+)+$").unwrap();
        assert!(re.is_match(&hay));
        let mut hay2 = hay.clone();
        hay2.push(b'b');
        assert!(!re.is_match(&hay2));
        let re2 = Regex::new("(a|aa)+$").unwrap();
        assert!(!re2.is_match(&hay2));
    }

    #[test]
    fn errors() {
        for pat in [
            "(abc",
            "[abc",
            "a**",
            "*a",
            r"\y",
            "(?=a)*",
            "(?!a)+",
            "(?<=a)*",
            "(?<!a)+",
            "a{3,2}",
            "[z-a]",
            "a\\",
            // Unbounded / over-wide lookbehind is rejected, not
            // silently approximated.
            r"(?<=a+)b",
            r"(?<!a*)b",
            r"(?<=a{2,})b",
            r"(?<=.*x)b",
            r"(?<=(?:ab|a+)c)b",
            r"(?<=a{1025})b",
            "(?<a)b",
        ] {
            assert!(Regex::new(pat).is_err(), "expected error: {pat}");
        }
        // Literal brace when not a valid repetition form.
        assert_eq!(m("a{", b"a{"), Some((0, 2)));
        assert_eq!(m("a{,3}", b"a{,3}"), Some((0, 5)));
    }

    #[test]
    fn realistic_patterns() {
        assert_eq!(m(r"status=\d{3}", b"GET / status=404 ms=3"), Some((6, 16)));
        assert_eq!(
            m(r"[A-Z][a-z]+ [A-Z][a-z]+", b"hi John Smith !"),
            Some((3, 13))
        );
        assert_eq!(m(r"\d{4}-\d{2}-\d{2}", b"on 2026-12-28 ok"), Some((3, 13)));
        assert_eq!(m(r"ERROR|WARN|FATAL", b"xx WARN yy"), Some((3, 7)));
        assert_eq!(m(r".*ERROR.*", b"a ERROR b"), Some((0, 9)));
    }
    #[test]
    fn lookahead() {
        // Positive / negative, zero-width (span excludes the look).
        assert_eq!(m(r"ERROR(?= status=5)", b"ERROR status=500"), Some((0, 5)));
        assert_eq!(m(r"ERROR(?= status=5)", b"ERROR status=200"), None);
        assert_eq!(m(r"ERROR(?! status=5)", b"ERROR status=200"), Some((0, 5)));
        assert_eq!(m(r"ERROR(?! status=5)", b"ERROR status=500"), None);
        // Backtracking interaction: run lengths tried in priority
        // order against the lookahead.
        assert_eq!(m(r"\d+(?=ms)", b"took 42ms ok"), Some((5, 7)));
        assert_eq!(m(r"a+?(?=b)", b"aab"), Some((0, 2)));
        assert_eq!(m(r"status=\d+(?!\d)", b"status=200x"), Some((0, 10)));
        // Alternation inside, and priority outside.
        assert_eq!(m(r"x(?=a|b)", b"xb"), Some((0, 1)));
        assert_eq!(m(r"x(?=a|b)", b"xc"), None);
        assert_eq!(m(r"(?:ab(?=c)|a)", b"abc"), Some((0, 2)));
        assert_eq!(m(r"(?:ab(?=c)|a)", b"abd"), Some((0, 1)));
        // Classic double lookahead over a line.
        assert_eq!(
            m(r"^(?=.*ERROR)(?=.*status=5).+", b"xx ERROR yy status=500"),
            Some((0, 22))
        );
        assert_eq!(
            m(r"^(?=.*ERROR)(?=.*status=5).+", b"xx ERROR yy status=200"),
            None
        );
        // Inner anchors see the full haystack / position.
        assert_eq!(m(r"(?=^abc)abc", b"abc"), Some((0, 3)));
        assert_eq!(m(r"(?=^abc)abc", b"xabc"), None);
        assert_eq!(m(r"abc(?=\z)", b"abc"), Some((0, 3)));
        assert_eq!(m(r"abc(?=\z)", b"abcd"), None);
        assert_eq!(m(r"\w+(?=\b@)", b"bob@x"), Some((0, 3)));
        // Nested lookahead.
        assert_eq!(m(r"(?=(?=ab)a)ab", b"ab"), Some((0, 2)));
        assert_eq!(m(r"(?=(?!ab)a)a.", b"ac"), Some((0, 2)));
        assert_eq!(m(r"(?=(?!ab)a)a.", b"ab"), None);
        // Empty lookahead: (?=) always holds, (?!) never.
        assert_eq!(m(r"(?=)a", b"a"), Some((0, 1)));
        assert_eq!(m(r"(?!)a", b"a"), None);
        // Prefix literal after a lookahead still prefilters.
        assert_eq!(m(r"(?=ERROR)ERR", b"xxERROR"), Some((2, 5)));
        // Empty-iteration safety: repeat of a zero-width body.
        assert!(Regex::new(r"(?:(?=x)a?)*").unwrap().is_match(b"xa"));
        // Count, incl. the large-haystack candidate paths.
        assert_eq!(
            Regex::new(r"ERROR(?= status=5)")
                .unwrap()
                .count(b"ERROR status=500 ERROR status=200 ERROR status=503"),
            2
        );
        let mut hay = Vec::new();
        for i in 0..2000 {
            hay.extend_from_slice(format!("INFO status={} ms=3\n", 200 + i % 4).as_bytes());
        }
        hay.extend_from_slice(b"ERROR status=500 ms=9\nERROR status=200 ms=9\n");
        assert!(hay.len() > 8192);
        assert_eq!(Regex::new(r"ERROR(?= status=5)").unwrap().count(&hay), 1);
        assert_eq!(Regex::new(r"\d+(?= ms=)").unwrap().count(&hay), 2002);
        assert_eq!(Regex::new(r"status=\d{3}(?!\d)").unwrap().count(&hay), 2002);
    }

    #[test]
    fn lookbehind() {
        // Positive / negative, zero-width (span excludes the look).
        assert_eq!(m(r"(?<=status=)\d+", b"status=200 ms=3"), Some((7, 10)));
        assert_eq!(m(r"(?<=status=)\d+", b"code=200"), None);
        assert_eq!(m(r"(?<!status=)\d+", b"code=200"), Some((5, 8)));
        assert_eq!(m(r"(?<!\$)\d+", b"a $5 b 7"), Some((7, 8)));
        // At the very start there is nothing behind.
        assert_eq!(m(r"(?<=a)b", b"b"), None);
        assert_eq!(m(r"(?<!a)b", b"b"), Some((0, 1)));
        // Fixed width with classes / alternation.
        assert_eq!(m(r"(?<=\d{3} )\w+", b"404 NotFound"), Some((4, 12)));
        assert_eq!(
            m(r"(?<=ERROR |WARN )\w+", b"xx WARN slow yy"),
            Some((8, 12))
        );
        // Variable bounded width: every start in range is tried,
        // and any path ending at the position counts (`a|ab`
        // ending at 2, not just the priority-first end at 1).
        assert_eq!(m(r"(?<=a{2,3})b", b"aab"), Some((2, 3)));
        assert_eq!(m(r"(?<=a{2,3})b", b"aaab"), Some((3, 4)));
        assert_eq!(m(r"(?<=a{2,3})b", b"aaaab"), Some((4, 5)));
        assert_eq!(m(r"(?<=a|ab)c", b"abc"), Some((2, 3)));
        assert_eq!(m(r"(?<=ab|a)c", b"abc"), Some((2, 3)));
        assert_eq!(m(r"(?<!a|ab)c", b"abc"), None);
        assert_eq!(m(r"(?<=WARN |ERROR )\w+", b"WARN slow"), Some((5, 9)));
        assert_eq!(m(r"(?<=WARN |ERROR )\w+", b"ERROR boom"), Some((6, 10)));
        // Optional inside: width 0..=1.
        assert_eq!(m(r"(?<=a?)b", b"b"), Some((0, 1)));
        assert_eq!(m(r"(?<=a?)b", b"ab"), Some((1, 2)));
        // Empty lookbehind: (?<=) always holds, (?<!) never.
        assert_eq!(m(r"(?<=)a", b"a"), Some((0, 1)));
        assert_eq!(m(r"(?<!)a", b"a"), None);
        // Trailing lookbehind + run-length priority.
        assert_eq!(m(r"\d+(?<=5)", b"took 125 ok"), Some((5, 8)));
        assert_eq!(m(r"\d+(?<!5)", b"took 124 ok"), Some((5, 8)));
        // Inner anchors see the full haystack.
        assert_eq!(m(r"(?<=^ab)c", b"abc"), Some((2, 3)));
        assert_eq!(m(r"(?<=^ab)c", b"xabc"), None);
        assert_eq!(m(r"(?<=\bERROR )\w+", b"xx ERROR boom"), Some((9, 13)));
        // Nested lookaround both ways.
        assert_eq!(m(r"(?<=(?=ab)ab)c", b"abc"), Some((2, 3)));
        assert_eq!(m(r"(?=(?<=a)b)bc", b"abc"), Some((1, 3)));
        assert_eq!(m(r"(?<=(?<=x)ab)c", b"xabc"), Some((3, 4)));
        // Alternation priority outside.
        assert_eq!(m(r"(?:(?<=a)bc|b)", b"abc"), Some((1, 3)));
        assert_eq!(m(r"(?:(?<=a)bc|b)", b"xbc"), Some((1, 2)));
        // find_from at the match start: the required literal sits
        // before `from` and must not be missed.
        let re = Regex::new(r"(?<=status=)\d+").unwrap();
        assert_eq!(re.find_from(b"status=200", 7), Some((7, 10)));
        assert_eq!(re.find_from(b"status=200 status=404", 10), Some((18, 21)));
        // Count, incl. the large-haystack candidate paths.
        assert_eq!(
            Regex::new(r"(?<=status=)\d+")
                .unwrap()
                .count(b"status=200 status=404 code=500"),
            2
        );
        // Negative lookbehind only excludes the position right
        // after `status=`; the digit suffix still matches.
        assert_eq!(
            Regex::new(r"(?<!status=)\d+")
                .unwrap()
                .count(b"status=200 code=404"),
            2
        );
        let mut hay = Vec::new();
        for i in 0..2000 {
            hay.extend_from_slice(
                format!("INFO user=u{} status={} ms=3\n", i % 7, 200 + i % 4).as_bytes(),
            );
        }
        hay.extend_from_slice(b"ERROR status=500 ms=9\n");
        assert!(hay.len() > 8192);
        assert_eq!(Regex::new(r"(?<=status=)\d+").unwrap().count(&hay), 2001);
        assert_eq!(Regex::new(r"(?<=ERROR status=)\d+").unwrap().count(&hay), 1);
        assert_eq!(Regex::new(r"(?<=ms=)\d+").unwrap().count(&hay), 2001);
        assert_eq!(Regex::new(r"(?<=status=)\d{3}").unwrap().count(&hay), 2001);
    }

    #[test]
    fn dfa_matches_pike() {
        // Lazy DFA must reproduce Pike leftmost-first semantics
        // exactly, anchored at every start and unanchored.
        let pats = [
            r"status=\d+",
            r"\d{4}-\d{2}-\d{2}",
            r"ERROR|WARN|FATAL",
            r".*ERROR.*",
            r"(foo|foobar)",
            r"a+?",
            r"<.*?>",
            r"(a|aa)+$",
            r"\bword\b",
            r"\Bord",
            r"^abc",
            r"abc$",
            r"a{2,3}?",
            r"[A-Z][a-z]+",
            r"\w+@\w+",
            r"x*y",
            r"(ab)+c",
            r"\d+\B",
            r"a?a",
            r"a*a",
            r"\s+$",
            r"^\s+",
            r"colou?r",
            r"(?:ab|a)b",
            r"\d{2,3}\b",
            r"[^a-z]+",
            r".+",
            r".*?",
            r"z*",
        ];
        let hays: &[&[u8]] = &[
            b"",
            b"a",
            b"aaa",
            b"status=200 status=404",
            b"on 2026-12-28 ok",
            b"xx WARN yy ERROR",
            b"a ERROR b\nc ERROR d",
            b"foobar",
            b"<a><b>",
            b"a word here swordfish",
            b"abcdef",
            b"xabc",
            b"hi John Smith !",
            b"mail bob@example x",
            b"xxxy",
            b"ababc",
            b"123a",
            b"color colour",
            b"  pad  ",
            b"ms=42 ms=7",
            b"ABC123def",
            b"zzzz",
            b"\n\nERROR\n",
        ];
        for pat in pats {
            let re = Regex::new(pat).unwrap();
            if !re.dfa_ok {
                // Prefix-tail / alternation shapes never build
                // the DFA (round 20); Pike equivalence for them
                // is covered by the count/find tests.
                continue;
            }
            let mut dfa = Dfa::new(&re);
            let mut vm = Vm::new(&re.prog, &re.looks);
            for hay in hays {
                assert_eq!(
                    dfa.search(hay, 0).unwrap(),
                    re.run_search(hay, 0, &mut vm),
                    "search {pat} on {hay:?}"
                );
                for start in 0..=hay.len() {
                    assert_eq!(
                        dfa.anchored(hay, start).unwrap(),
                        re.run_anchored_pike(hay, re.start, start, &mut vm),
                        "anchored {pat} at {start} on {hay:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn large_haystack_paths() {
        // > 8192 bytes exercises DFA find; count always uses it.
        let mut hay = Vec::new();
        for i in 0..2000 {
            hay.extend_from_slice(
                format!("2026-12-28 INFO worker-1 status={} ms=3\n", 200 + i % 4).as_bytes(),
            );
        }
        hay.extend_from_slice(b"2026-12-28 ERROR boom status=500\n");
        let n = hay.len();
        assert!(n > 8192);
        assert_eq!(Regex::new(r"status=\d+").unwrap().count(&hay), 2001);
        assert_eq!(Regex::new(r"\d{4}-\d{2}-\d{2}").unwrap().count(&hay), 2001);
        assert_eq!(Regex::new(r"ERROR|WARN|FATAL").unwrap().count(&hay), 1);
        assert_eq!(Regex::new(r".*ERROR.*").unwrap().count(&hay), 1);
        assert_eq!(
            Regex::new(r".*ERROR.*").unwrap().find(&hay),
            Some((n - 33, n - 1))
        );
        assert_eq!(Regex::new(r"\d+").unwrap().count(&hay), 2000 * 6 + 4);
    }

    #[test]
    fn pair_mask_alt_and_prefix_tail() {
        // Round-17 dense shapes: three-plus literal alternatives
        // (two-byte pair mask on 16-byte/SWAR scans; the `F` of
        // INFO must not become a FATAL candidate) and prefix
        // tails ([Lit][Run] / [Lit][Look exact-lit] descriptor).
        // Haystacks exceed the SIMD/SWAR scan thresholds.
        let mut hay = Vec::new();
        for i in 0..500 {
            hay.extend_from_slice(
                format!(
                    "INFO user={} worker-{} status={} WARN FATAL ERROR\n",
                    ["alice", "bob"][i % 2],
                    i % 64,
                    200 + i % 4
                )
                .as_bytes(),
            );
        }
        assert!(hay.len() > 8192);
        let count = |pat: &str| Regex::new(pat).unwrap().count(&hay);
        assert_eq!(count(r"ERROR|WARN|FATAL"), 1500);
        assert_eq!(count(r"ERROR|ERR|WARN|FATAL"), 1500);
        assert_eq!(count(r"ERR|ERROR|WARN|FATAL"), 1500);
        assert_eq!(count(r"ERROR|WARN|FATAL|DEBUG|TRACE"), 1500);
        assert_eq!(count(r"worker-\d+"), 500);
        assert_eq!(count(r"worker-\d+?"), 500);
        // i%64 is one digit for 80 of the 500 lines; {2,3} needs two.
        assert_eq!(count(r"worker-\d{2,3}"), 420);
        assert_eq!(count(r"status=\d+"), 500);
        assert_eq!(count(r"INFO(?! user=alice)"), 250);
        assert_eq!(count(r"INFO(?= user=bob)"), 250);
        // Alternation order at a shared start, pair-mask path.
        assert_eq!(
            m(r"ERR|ERROR|WARN|FATAL", b"xx ERROR yy WARN zz FATAL"),
            Some((3, 6))
        );
        assert_eq!(
            m(r"ERROR|ERR|WARN|FATAL", b"xx ERROR yy WARN zz FATAL"),
            Some((3, 8))
        );
        // Tail boundaries: match ending exactly at haystack end,
        // prefix at end with no tail, lazy/bounded run ends.
        assert_eq!(m(r"worker-\d+", b"xx worker-123"), Some((3, 13)));
        assert_eq!(m(r"worker-\d+", b"xx worker-"), None);
        assert_eq!(m(r"worker-\d+?", b"xx worker-123"), Some((3, 11)));
        assert_eq!(m(r"worker-\d{2,3}", b"xx worker-1234"), Some((3, 13)));
        assert_eq!(m(r"INFO(?! user=alice)", b"INFO user=bob"), Some((0, 4)));
        assert_eq!(m(r"INFO(?! user=alice)", b"INFO user=alice"), None);
        assert_eq!(m(r"INFO(?= user=bob)", b"INFO user=bob"), Some((0, 4)));
    }

    #[test]
    fn sampled_anchor_and_factored_pair_mask() {
        // Round-18: sampled single-byte anchor (rare byte in
        // this haystack) and factored pair mask (shared second
        // byte). Skewed haystacks: the sampled region must not
        // change counts when the rest is dense in anchor bytes.
        let mut hay = Vec::new();
        for i in 0..400 {
            hay.extend_from_slice(
                format!(
                    "2026-12-28 INFO user={} worker-{} status={} ERROR WARN FATAL\n",
                    ["alice", "bob"][i % 2],
                    i % 64,
                    200 + i % 4
                )
                .as_bytes(),
            );
        }
        // Dense tail of anchor bytes / false candidates.
        hay.extend_from_slice(&[b'k'; 5000]);
        hay.extend_from_slice(b"FFFF INFOINFO worker-worker- status=status=");
        let count = |pat: &str| Regex::new(pat).unwrap().count(&hay);
        assert_eq!(count(r"worker-\d+"), 400);
        assert_eq!(count(r"status=\d+"), 400);
        assert_eq!(count(r"INFO(?! user=alice)"), 202);
        assert_eq!(count(r"ERROR|WARN|FATAL"), 1200);
        assert_eq!(count(r"FATAL|WARN|ERROR"), 1200);
        assert_eq!(count(r"INFO"), 402);
        // Spans identical to a naive scan for the alternation.
        let re = Regex::new(r"ERROR|WARN|FATAL").unwrap();
        let mut spans = Vec::new();
        let mut pos = 0;
        while let Some((s, e)) = re.find_from(&hay, pos) {
            spans.push((s, e));
            pos = e;
        }
        assert_eq!(spans.len(), 1200);
        assert!(spans.windows(2).all(|w| w[0].1 <= w[1].0));
    }

    #[test]
    fn plan_matches_pike() {
        // Anchored tail-plan interpreter must reproduce Pike
        // leftmost-first ends exactly at every start position.
        let pats = [
            r"\d+",
            r"worker-\d+",
            r"status=\d+",
            r"status=(200|404|500)",
            r"ms=\d{2,3}\b",
            r"\d{4}-\d{2}-\d{2}",
            r"user=\w+",
            r"[A-Z]{4,}",
            r"\w+@\w+",
            r"colou?r",
            r"a{2,3}?",
            r"a+?b",
            r"(?:ab|a)b",
            r"\bERROR\b",
            r"x*y",
            r"\d+\B",
            r"[^a-z]+",
            r"a?a",
            r"(foo|foobar)bar",
            r"status=(20|200|404)",
            r"\s+$",
            r"^abc",
            r"abc$",
            r"[0-9]{2,}",
            r"\d{2,3}?",
            r"(?:https?://)?\w+",
            r"(?:ERROR|WARN)+",
            r"[A-Z][a-z]+(?: [A-Z][a-z]+)*",
            r"(\w+)=(\d+)",
            r"[A-Z]+|[a-z]+",
            r"(\d+-?)+",
            r"(foo|bar|baz)+qux",
            r".*status=\d+.*",
            r"(?:ab|cd)+e",
            r"(?:a?b)+",
            r"(?:\d+,)*\d+",
            r"[a-z]+|[0-9]+x",
            r"ERROR(?= status=5)",
            r"ERROR(?! status=5)",
            r"\d+(?=ms)",
            r"status=\d+(?!\d)",
            r"(?=.*ERROR).+",
            r"x(?=a|b)",
            r"a+?(?=b)",
            r"(?:ab(?=c)|a)",
            r"(?=^abc)abc",
            r"\w+(?=@)",
            r"(?=ERROR)ERR",
        ];
        let hays: &[&[u8]] = &[
            b"",
            b"a",
            b"aaa",
            b"status=200 status=404 status=20 status=5000",
            b"worker-1 worker- worker-123x",
            b"ms=3 ms=42 ms=123 ms=1234 ms=42x",
            b"on 2026-12-28 and 2026-1-1 ok",
            b"user=bob_1 user= user=x@y",
            b"INFO WARNx ABC DEF",
            b"mail bob@example x a@b",
            b"color colour colouur",
            b"aab aaab b",
            b"ERROR errors ERRORx xERROR",
            b"xxxy y x",
            b"123a 123 12",
            b"foobarbar foobar",
            b"  pad  ",
            b"abcdef xabc",
            b"http://example https://x example",
            b"status=2000",
            b"a=1 bb=22 ccc x=9 status=200 ms=3",
            b"ABC def GHI jkl 123",
            b"1-22-333 4- 5--6 789",
            b"foobar qux foobazqux barfoo",
            b"line status=200 end\nno match here\nstatus=404 x status=500 y",
            b"abcdabe cdab e",
            b"b ab aab ba",
            b"1,22,333 4, 5",
            b"abc 123x 456 def",
            b"ERROR status=500 ERROR status=200 ms=42 42ms aab abc abd bob@x",
        ];
        for pat in pats {
            let re = Regex::new(pat).unwrap();
            let mut vm = Vm::new(&re.prog, &re.looks);
            for hay in hays {
                for start in 0..=hay.len() {
                    let mut dfa = None;
                    assert_eq!(
                        re.run_anchored(hay, start, &mut vm, &mut dfa),
                        re.run_anchored_pike(hay, re.start, start, &mut vm),
                        "anchored {pat} at {start} on {hay:?}"
                    );
                }
                // count == iterated find_from, and find == first.
                let mut n = 0u64;
                let mut pos = 0usize;
                while let Some((a, b)) = re.find_from(hay, pos) {
                    n += 1;
                    pos = if b > a { b } else { b + 1 };
                    if pos > hay.len() {
                        break;
                    }
                }
                assert_eq!(re.count(hay), n, "count {pat} on {hay:?}");
            }
        }
    }

    #[test]
    fn dense_count_large() {
        let mut hay = Vec::new();
        for i in 0..5000 {
            hay.extend_from_slice(
                format!(
                    "worker-{} status={} ms={} user=u{} 2026-12-28\n",
                    i % 16,
                    200 + i % 4,
                    i % 900,
                    i
                )
                .as_bytes(),
            );
        }
        assert_eq!(Regex::new(r"\d+").unwrap().count(&hay), 5000 * 7);
        assert_eq!(Regex::new(r"worker-\d+").unwrap().count(&hay), 5000);
        assert_eq!(
            Regex::new(r"status=(200|404|500)").unwrap().count(&hay),
            1250
        );
        assert_eq!(Regex::new(r"ms=\d{2,3}\b").unwrap().count(&hay), 5000 - 60);
        assert_eq!(Regex::new(r"\d{4}-\d{2}-\d{2}").unwrap().count(&hay), 5000);
    }

    #[test]
    fn backreferences_numbered() {
        assert_eq!(m(r"(\w+) \1", b"the the cat"), Some((0, 7)));
        assert_eq!(m(r"(\w+) \1", b"the cat"), None);
        assert_eq!(m(r"(\w+) \1", b"a bb bb c"), Some((2, 7)));
        // Greedy capture backtracks to a shorter word.
        assert_eq!(m(r"(\w+)\1", b"abcabc"), Some((0, 6)));
        assert_eq!(m(r"(\w+)\1", b"aaaa"), Some((0, 4)));
        // Two groups, both referenced.
        assert_eq!(
            m(r"(\w+)=(\w+) \1=\2", b"x user=alice user=alice y"),
            Some((2, 23))
        );
        assert_eq!(m(r"(\w+)=(\w+) \1=\2", b"user=alice user=bob"), None);
        // Alternation capture.
        assert_eq!(m(r"(ERROR|WARN) .* \1", b"WARN x WARN"), Some((0, 11)));
        assert_eq!(m(r"(ERROR|WARN) .* \1", b"WARN x ERROR"), None);
        // Nested groups: \1 outer, \2 inner.
        assert_eq!(m(r"((\w+)-) \2 \1", b"ab- ab ab-"), Some((0, 10)));
        // Repeated group captures its last iteration.
        assert_eq!(m(r"(a|b)+ \1", b"ab b"), Some((0, 4)));
        assert_eq!(m(r"(a|b)+ \1", b"ab a"), None);
        // Optional group that did not participate: backref fails,
        // the other alternative can still match.
        assert_eq!(m(r"(a)?b \1", b"b "), None);
        assert_eq!(m(r"(a)?b \1", b"ab a"), Some((0, 4)));
        assert_eq!(m(r"((a)|b) \2", b"b "), None);
        // Empty capture matches empty.
        assert_eq!(m(r"(a*)b\1", b"ba"), Some((0, 1))); // empty capture, empty backref
        assert_eq!(m(r"(a*)b\1", b"aabaa"), Some((0, 5)));
        // Quantified backreference.
        assert_eq!(m(r"(ab) \1+", b"ab ababab"), Some((0, 9)));
        assert_eq!(m(r"(ab) \1{2}", b"ab abab"), Some((0, 7)));
        // Case-sensitive exact bytes.
        assert_eq!(m(r"(\w+) \1", b"Ab ab"), None);
        // Anchors and boundaries around backreferences.
        assert_eq!(m(r"^(\w+) \1$", b"hey hey"), Some((0, 7)));
        assert_eq!(m(r"\b(\w+) \1\b", b"x hey hey y"), Some((2, 9)));
        // Count / find_from over multiple matches.
        let re = Regex::new(r"(\w+) \1").unwrap();
        assert_eq!(re.count(b"a a b b c d"), 2);
        assert_eq!(re.find_from(b"a a b b", 3), Some((4, 7)));
        assert!(re.is_match(b"zz zz"));
        // Literal prefix prefilter shape.
        assert_eq!(
            m(r"status=(\d+) status=\1", b"xx status=404 status=404 yy"),
            Some((3, 24))
        );
        // Lookahead combined with a backreference.
        assert_eq!(m(r"(?=\w+ )(\w+) \1", b"hey hey"), Some((0, 7)));
    }

    #[test]
    fn backreferences_named() {
        assert_eq!(m(r"(?P<w>\w+) \k<w>", b"the the"), Some((0, 7)));
        assert_eq!(m(r"(?<w>\w+) \k<w>", b"the the"), Some((0, 7)));
        assert_eq!(m(r"(?P<w>\w+) (?P=w)", b"the the"), Some((0, 7)));
        assert_eq!(
            m(r"(?P<lvl>ERROR|WARN) .* \k<lvl>", b"ERROR x ERROR"),
            Some((0, 13))
        );
        assert_eq!(m(r"(?P<lvl>ERROR|WARN) .* \k<lvl>", b"ERROR x WARN"), None);
        // Named group is also numbered.
        assert_eq!(m(r"(?P<w>\w+) \1", b"the the"), Some((0, 7)));
        // Named group without any backreference still matches
        // (and takes the non-backtracking engines).
        assert_eq!(m(r"(?P<w>\w+)@(?P<h>\w+)", b"a user@host b"), Some((2, 11)));
    }

    #[test]
    fn backreference_errors() {
        for pat in [
            r"\1",                // no group 1
            r"(a) \2",            // group 2 undefined
            r"(\1)",              // self reference (not yet closed)
            r"\1(a)",             // forward reference
            r"(?P<w>a) (?P<w>b)", // duplicate name
            r"(?P<1w>a)",         // invalid name
            r"(?P<>a)",           // empty name
            r"(?<w>a) \k<x>",     // undefined name
            r"(?<w>a) (?P=x)",    // undefined name
            r"(?<w>a) \kw",       // \k without <...>
            r"(?=(a)) \1",        // group defined inside lookahead
            r"(a) (?=\1)",        // backreference inside lookahead
            r"(a) (?<=\1)",       // backreference inside lookbehind
            r"(?<w>a",            // unclosed named group
        ] {
            assert!(Regex::new(pat).is_err(), "expected error: {pat}");
        }
    }

    #[test]
    fn backreference_bounded() {
        // Catastrophic shape: the step budget fails the attempt
        // instead of hanging. (An unbounded engine would also
        // eventually answer None here; the bound only risks
        // missing a match on shapes whose search exceeds it.)
        let mut hay = vec![b'a'; 32];
        hay.push(b'b');
        let re = Regex::new(r"(a+)+\1$").unwrap();
        assert!(!re.is_match(&hay));
        // Same shape with a real match is found fast.
        let hay2 = vec![b'a'; 32];
        assert!(re.is_match(&hay2));
        // Deep multi-byte repeat hits the depth cap, not the stack.
        let hay3 = b"ab".repeat(50_000);
        let re3 = Regex::new(r"(ab)+ \1").unwrap();
        assert!(!re3.is_match(&hay3));
    }

    #[test]
    fn first_set_scan_matches_scalar() {
        let class = class_range(b'A', b'Z');
        let tables = class_tables(&class);
        let mut hay = vec![b'a'; 500];
        hay[37] = b'Q';
        hay[499] = b'Z';
        assert_eq!(find_in_set(&class, &tables, &hay, 0), Some(37));
        assert_eq!(find_in_set(&class, &tables, &hay, 38), Some(499));
        assert_eq!(find_in_set(&class, &tables, &hay, 500), None);
        // Nibble false positives must be verified away: set {0x01, 0x10}
        // tables also flag 0x00 and 0x11.
        let mut c: Class = [0; 4];
        class_set(&mut c, 0x01);
        class_set(&mut c, 0x10);
        let t = class_tables(&c);
        let hay2 = [0x00u8; 64];
        assert_eq!(find_in_set(&c, &t, &hay2, 0), None);
        let mut hay3 = [0x11u8; 64];
        hay3[40] = 0x10;
        assert_eq!(find_in_set(&c, &t, &hay3, 0), Some(40));
    }

    /// Differential: candidate generation (anchor / Seek /
    /// first-set) + bytecode VM must produce exactly the spans
    /// of brute-force anchored attempts at every position.
    #[test]
    fn bt_candidate_generation_matches_bruteforce() {
        let patterns = [
            r"(\w+) \1",
            r"(\w+?) \1",
            r"([a-z]+) \1",
            r"(\d+) \1",
            r"(a+)a\1",
            r"(ab|a) \1",
            r"(\w+) \w+ \1",
            r"(\w+) .*repeat=\1",
            r"(.)\1",
            r"((\w)(\w)) \1",
            r"(\w+)=(\w+) \1=\2",
            r"(\w+)@\1",
            r"(a?)*\1",
            r"(ab)+ \1",
            r"(\w{2,3}) \1",
            r"x(\w+) \1",
            r"(\w+) \1$",
            r"^(\w+) \1",
            r"(ERROR|WARN) .*repeat=\1",
            r"(\w+) .* \1",
            r"([ab]+) \1 \1",
        ];
        let mut haystacks: Vec<Vec<u8>> = vec![
            b"the the cat dog dog a a aa aa ab ab".to_vec(),
            b"user=alice repeat=alice user=bob repeat=carol".to_vec(),
            b"ERROR x repeat=ERROR WARN y repeat=ERROR".to_vec(),
            b"aaaa aaaa aaa aaa aa aa a a".to_vec(),
            b"a=b a=b c=d a=c x@y x@x".to_vec(),
            b"123 123 12 123 1 1".to_vec(),
            b"".to_vec(),
            b" ".to_vec(),
            b"no repeats here at all".to_vec(),
        ];
        // Deterministic pseudo-random haystacks over a small
        // alphabet so backreferences actually hit.
        let alphabet = b"ab c=repeatw01\n";
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for len in [37usize, 211, 1024] {
            let mut hay = Vec::with_capacity(len);
            for _ in 0..len {
                hay.push(alphabet[(rnd() % alphabet.len() as u64) as usize]);
            }
            haystacks.push(hay);
        }
        for pat in patterns {
            let re = Regex::new(pat).unwrap();
            assert!(re.bt.is_some(), "pattern should take bt path: {pat}");
            for hay in &haystacks {
                // Brute force: anchored attempt at every start.
                let mut scratch = BtScratch::new();
                let mut brute = Vec::new();
                let mut pos = 0usize;
                while pos <= hay.len() {
                    match re.bt_anchored(hay, pos, None, &mut scratch) {
                        Some(e) => {
                            brute.push((pos, e));
                            pos = if e > pos { e } else { e + 1 };
                        }
                        None => pos += 1,
                    }
                }
                // Public API spans.
                let mut spans = Vec::new();
                let mut pos = 0usize;
                while let Some((a, b)) = re.find_from(hay, pos) {
                    spans.push((a, b));
                    pos = if b > a { b } else { b + 1 };
                    if pos > hay.len() {
                        break;
                    }
                }
                assert_eq!(spans, brute, "span mismatch pat={pat} hay={hay:?}");
                assert_eq!(
                    re.count(hay),
                    brute.len() as u64,
                    "count mismatch pat={pat} hay={hay:?}"
                );
            }
        }
    }

    #[test]
    fn iter_split_replace_api() {
        let re = Regex::new(r"\d+").unwrap();
        assert_eq!(re.captures_len(), 1);
        assert_eq!(Regex::new(r"(\w+) (\w+)").unwrap().captures_len(), 3);
        assert_eq!(
            re.find_iter(b"a12 b3 cd456").collect::<Vec<_>>(),
            vec![(1, 3), (5, 6), (9, 12)]
        );
        assert_eq!(re.find_iter(b"a12").count() as u64, re.count(b"a12"));
        // Empty matches: yielded per byte plus once at end.
        let empty = Regex::new(r"x*").unwrap();
        assert_eq!(
            empty.find_iter(b"ab").collect::<Vec<_>>(),
            vec![(0, 0), (1, 1), (2, 2)]
        );
        assert_eq!(empty.count(b"ab"), 3);
        let comma = Regex::new(r",").unwrap();
        assert_eq!(comma.split(b"a,b,"), vec![&b"a"[..], &b"b"[..], &b""[..]]);
        assert_eq!(re.split(b"a12b3c"), vec![&b"a"[..], &b"b"[..], &b"c"[..]]);
        assert_eq!(re.replace_all(b"a12b3", b"[$0]"), b"a[12]b[3]".to_vec());
        assert_eq!(re.replace_all(b"a12", b"$$${0}"), b"a$12".to_vec());
        assert_eq!(empty.replace_all(b"ab", b"-"), b"-a-b-".to_vec());
        // Factored pair mask (shared second byte) on a large
        // haystack, all sharing positions.
        let mut hay = Vec::new();
        for _ in 0..400 {
            hay.extend_from_slice(b"INFO ERROR WARN FATAL DEBUG\n");
        }
        for pat in [
            r"ERROR|WARN|FATAL",
            r"WARN|FATAL|ERROR",
            r"WARN|ERROR|FATAL",
        ] {
            assert_eq!(Regex::new(pat).unwrap().count(&hay), 1200, "{pat}");
        }
    }
}
