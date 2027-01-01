//! Full competitor matrix (round 21): every typedcaps fast op vs
//! relevant crates. Identical outputs asserted where formats match.
//! Min/median ms, interleaved rounds. Bench crate only.
use std::collections::hash_map::DefaultHasher;
use std::hash::{BuildHasher, Hash, Hasher};
use std::hint::black_box;
use std::time::Instant;
use typedcaps::fast::{self, Regex};

fn log_data(mb: usize) -> String {
    let mut s = String::with_capacity(mb * 1_000_000 + 1024);
    let mut x: u64 = 0x9e3779b97f4a7c15;
    let mut rnd = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let users = ["alice", "bob42", "carol_x", "dave99", "erin", "frank_z"];
    let msgs = ["request ok", "cache miss", "retry scheduled", "slow query"];
    while s.len() < mb * 1_000_000 {
        let r = rnd();
        let level = if r % 97 == 0 {
            "ERROR"
        } else if r % 31 == 0 {
            "WARN"
        } else if r % 997 == 0 {
            "FATAL"
        } else {
            "INFO"
        };
        s.push_str(&format!(
            "2026-12-{:02}T{:02}:{:02}:{:02} {} user={} worker-{} status={} ms={} msg=\"{}\"\n",
            1 + r % 28,
            r % 24,
            r % 60,
            (r >> 8) % 60,
            level,
            users[(r >> 16) as usize % 6],
            r % 64,
            [200, 201, 301, 404, 500, 503][(r >> 24) as usize % 6],
            1 + r % 900,
            msgs[(r >> 32) as usize % 4]
        ));
    }
    s
}

fn race<T: PartialEq + std::fmt::Debug>(
    name: &str,
    rounds: usize,
    mut a: impl FnMut() -> T,
    mut b: impl FnMut() -> T,
) {
    let (ra, rb) = (a(), b());
    assert_eq!(ra, rb, "{name}: outputs differ");
    let (mut ta, mut tb) = (Vec::new(), Vec::new());
    for i in 0..rounds {
        if i % 2 == 0 {
            let t = Instant::now();
            black_box(a());
            ta.push(t.elapsed().as_secs_f64() * 1e3);
            let t = Instant::now();
            black_box(b());
            tb.push(t.elapsed().as_secs_f64() * 1e3);
        } else {
            let t = Instant::now();
            black_box(b());
            tb.push(t.elapsed().as_secs_f64() * 1e3);
            let t = Instant::now();
            black_box(a());
            ta.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    let mm = |v: &mut Vec<f64>| {
        v.sort_by(|x, y| x.partial_cmp(y).unwrap());
        (v[0], v[v.len() / 2])
    };
    let (amin, amed) = mm(&mut ta);
    let (bmin, bmed) = mm(&mut tb);
    let verdict = if amin < bmin * 0.95 {
        "WIN"
    } else if amin > bmin * 1.05 {
        "LOSS"
    } else {
        "TIE"
    };
    println!("{name:<44} ours {amin:8.2}/{amed:8.2} | alt {bmin:8.2}/{bmed:8.2} | {verdict}");
}

fn main() {
    let data = log_data(10);
    let b = data.as_bytes();
    println!("bytes {} lines {}", b.len(), data.matches('\n').count());
    // memchr absent / count_byte
    race(
        "memchr absent 0x01 10MB vs memchr crate",
        15,
        || {
            fast::memchr(0x01, b, 0)
                .map(|i| i as u64)
                .unwrap_or(u64::MAX)
        },
        || {
            memchr::memchr(0x01, b)
                .map(|i| i as u64)
                .unwrap_or(u64::MAX)
        },
    );
    race(
        "count_byte lines vs memchr iter",
        15,
        || fast::count_byte(b, b'\n'),
        || memchr::memchr_iter(b'\n', b).count() as u64,
    );
    race(
        "count_lines vs memchr iter",
        15,
        || fast::count_lines(b),
        || memchr::memchr_iter(b'\n', b).count() as u64,
    );
    // literal count
    race(
        "count_substring ERROR vs memmem",
        15,
        || fast::count_substring(b, b"ERROR"),
        || memchr::memmem::find_iter(b, b"ERROR").count() as u64,
    );
    race(
        "count_substring ERROR par4 vs memmem",
        15,
        || fast::count_substring_parallel(b, b"ERROR", 4),
        || memchr::memmem::find_iter(b, b"ERROR").count() as u64,
    );
    race(
        "find_substring absent vs memmem",
        15,
        || {
            fast::find_substring(b, b"zzqqx", 0)
                .map(|i| i as u64)
                .unwrap_or(u64::MAX)
        },
        || {
            memchr::memmem::find(b, b"zzqqx")
                .map(|i| i as u64)
                .unwrap_or(u64::MAX)
        },
    );
    // multi-pattern
    let pats: &[&[u8]] = &[b"ERROR", b"WARN", b"FATAL"];
    let ac = aho_corasick::AhoCorasick::new(["ERROR", "WARN", "FATAL"]).unwrap();
    race(
        "count_substrings 3 vs aho-corasick",
        11,
        || fast::count_substrings(b, pats),
        || ac.find_iter(b).count() as u64,
    );
    race(
        "count_prefix_digits status= vs regex",
        11,
        || fast::count_prefix_digits(b, b"status="),
        || {
            regex::Regex::new(r"status=\d+")
                .unwrap()
                .find_iter(&data)
                .count() as u64
        },
    );
    // regex patterns vs regex crate
    for p in [
        r"\d+",
        r"worker-\d+",
        r"status=\d+",
        r"user=\w+",
        r"status=(200|404|500)",
        r"ms=\d{2,3}\b",
        r"\d{4}-\d{2}-\d{2}",
        r"ERROR|WARN|FATAL",
        r".*ERROR.*",
        r"[A-Z]{4,}",
        r"\bERROR\b",
        r"zzqqx\d+",
        r"(\w+)=(\d+)",
        r"[A-Z]+|[a-z]+",
    ] {
        let ours = Regex::new(p).unwrap();
        let theirs = regex::Regex::new(p).unwrap();
        race(
            &format!("regex {p} vs regex crate"),
            9,
            || ours.count(data.as_bytes()),
            || theirs.find_iter(&data).count() as u64,
        );
    }
    // hash 10MB + small keys (values differ by design; compare time only via len)
    race(
        "fast_hash 10MB vs foldhash (time)",
        11,
        || {
            black_box(fast::fast_hash(b, 0));
            b.len() as u64
        },
        || {
            let mut h = foldhash::fast::FixedState::default().build_hasher();
            h.write(b);
            black_box(h.finish());
            b.len() as u64
        },
    );
    race(
        "fast_hash 10MB vs fxhash (time)",
        11,
        || {
            black_box(fast::fast_hash(b, 0));
            b.len() as u64
        },
        || {
            let mut h = rustc_hash::FxHasher::default();
            h.write(b);
            black_box(h.finish());
            b.len() as u64
        },
    );
    race(
        "fast_hash 10MB vs SipHash (time)",
        7,
        || {
            black_box(fast::fast_hash(b, 0));
            b.len() as u64
        },
        || {
            let mut h = DefaultHasher::new();
            h.write(b);
            black_box(h.finish());
            b.len() as u64
        },
    );
    let keys: Vec<String> = (0..100_000).map(|i| format!("key-{i}-user")).collect();
    race(
        "fast_hash 100k keys vs foldhash (time)",
        11,
        || {
            black_box(
                keys.iter()
                    .map(|k| fast::fast_hash(k.as_bytes(), 0))
                    .sum::<u64>(),
            );
            keys.len() as u64
        },
        || {
            black_box(
                keys.iter()
                    .map(|k| {
                        let mut h = foldhash::fast::FixedState::default().build_hasher();
                        k.hash(&mut h);
                        h.finish()
                    })
                    .sum::<u64>(),
            );
            keys.len() as u64
        },
    );
    // JSON
    race(
        "write_item_json 100k vs serde_json",
        11,
        || {
            let mut s = String::new();
            let mut n = 0u64;
            for i in 0..100_000u64 {
                s.clear();
                black_box(fast::write_item_json(&mut s, i, i * 3));
            }
            100_000
        },
        || {
            let mut n = 0u64;
            for i in 0..100_000u64 {
                black_box(
                    serde_json::json!({"id": i, "name": format!("item{i}"), "price": i * 3})
                        .to_string()
                        .len(),
                );
            }
            100_000
        },
    );
    let items: Vec<String> = (0..100_000u64)
        .map(|i| format!("{{\"id\":{},\"price\":{}}}", i, i * 3))
        .collect();
    race(
        "parse_item_id 100k vs serde_json struct",
        11,
        || {
            items
                .iter()
                .map(|s| fast::parse_item_id(s).unwrap())
                .sum::<u64>()
        },
        || {
            items
                .iter()
                .map(|s| {
                    #[derive(serde::Deserialize)]
                    struct It {
                        id: u64,
                    }
                    serde_json::from_str::<It>(s).unwrap().id
                })
                .sum::<u64>()
        },
    );
    let esc = "hello \"world\" \\ tab\t newline\n plain text here";
    race(
        "write_json_string 100k vs serde_json",
        11,
        || {
            let mut s = String::new();
            let mut n = 0u64;
            for _ in 0..100_000 {
                s.clear();
                fast::write_json_string(&mut s, esc);
                black_box(s.len());
            }
            100_000
        },
        || {
            let mut n = 0u64;
            for _ in 0..100_000 {
                black_box(serde_json::to_string(esc).unwrap().len());
            }
            100_000
        },
    );
    // CSV
    let mut csv = String::new();
    for i in 0..200_000u64 {
        csv.push_str(&format!("{i},name{i},{}\n", i % 1000));
    }
    let cb = csv.as_bytes();
    race(
        "csv_sum_column 200k vs csv crate",
        9,
        || fast::csv_sum_column(cb, 2).unwrap() as u64,
        || {
            let mut r = csv::ReaderBuilder::new().has_headers(false).from_reader(cb);
            r.records()
                .map(|r| r.unwrap()[2].parse::<i64>().unwrap())
                .sum::<i64>() as u64
        },
    );
    // HTTP
    let head =
        b"GET /index.html HTTP/1.1\r\nHost: example.com\r\nUser-Agent: test\r\nAccept: */*\r\n\r\n";
    race(
        "parse_http_head 200k vs httparse",
        11,
        || {
            let mut n = 0u64;
            for _ in 0..200_000 {
                black_box(fast::parse_http_request_head(head).unwrap().3);
            }
            200_000
        },
        || {
            let mut n = 0u64;
            for _ in 0..200_000 {
                let mut hs = [httparse::EMPTY_HEADER; 16];
                let mut r = httparse::Request::new(&mut hs);
                black_box(r.parse(head).unwrap().unwrap());
            }
            200_000
        },
    );
    // glob
    let paths: Vec<String> = (0..100_000)
        .map(|i| format!("src/mod{i}/file{i}.rs"))
        .collect();
    let gs = globset::Glob::new("**/*.rs").unwrap().compile_matcher();
    race(
        "glob **/*.rs 100k vs globset",
        11,
        || {
            paths
                .iter()
                .filter(|p| fast::glob_match(b"**/*.rs", p.as_bytes()))
                .count() as u64
        },
        || paths.iter().filter(|p| gs.is_match(p)).count() as u64,
    );
    // varint vs bincode
    race(
        "uvarint+zigzag 100k vs bincode",
        11,
        || {
            let mut buf = Vec::new();
            let mut n = 0u64;
            for i in 0..100_000i64 {
                buf.clear();
                fast::write_uvarint(&mut buf, fast::zigzag(i - 50_000));
                n = n.wrapping_add(
                    black_box(fast::unzigzag(fast::read_uvarint(&buf).unwrap().0)) as u64,
                );
            }
            black_box(n);
            100_000
        },
        || {
            let mut n = 0u64;
            for i in 0..100_000i64 {
                let v = bincode::serialize(&black_box(i - 50_000)).unwrap();
                black_box(&v);
                n = n.wrapping_add(black_box(bincode::deserialize::<i64>(&v).unwrap()) as u64);
            }
            black_box(n);
            100_000
        },
    );
    // walk (rg bench many/ tree: 10k files)
    let root_s = format!(
        "{}/workspace/typedcaps-rg-bench-data/many",
        std::env::var("HOME").unwrap()
    );
    let root = std::path::Path::new(&root_s);
    if root.exists() {
        race(
            "walk_count_size vs walkdir",
            7,
            || {
                let (c, s) = fast::walk_count_size(root).unwrap();
                c * 1_000_000 + s
            },
            || {
                let (mut c, mut s) = (0u64, 0u64);
                for e in walkdir::WalkDir::new(root) {
                    let e = e.unwrap();
                    if e.file_type().is_file() {
                        c += 1;
                        s += e.metadata().unwrap().len();
                    }
                }
                c * 1_000_000 + s
            },
        );
        race(
            "walk par vs ignore WalkParallel",
            7,
            || {
                let (c, s) = fast::walk_count_size_parallel(root, 4).unwrap();
                c * 1_000_000 + s
            },
            || {
                use std::sync::atomic::{AtomicU64, Ordering};
                let (c, s) = (AtomicU64::new(0), AtomicU64::new(0));
                ignore::WalkBuilder::new(root)
                    .threads(4)
                    .build_parallel()
                    .run(|| {
                        Box::new(|e| {
                            if let Ok(e) = e {
                                if e.file_type().map(|t| t.is_file()).unwrap_or(false) {
                                    c.fetch_add(1, Ordering::Relaxed);
                                    if let Ok(m) = e.metadata() {
                                        s.fetch_add(m.len(), Ordering::Relaxed);
                                    }
                                }
                            }
                            ignore::WalkState::Continue
                        })
                    });
                c.load(Ordering::Relaxed) * 1_000_000 + s.load(Ordering::Relaxed)
            },
        );
    }
    // copy_stream vs io::copy
    let out = std::cell::RefCell::new(Vec::<u8>::with_capacity(b.len()));
    race(
        "copy_stream 10MB vs io::copy (to Vec)",
        9,
        || {
            let mut o = out.borrow_mut();
            o.clear();
            let n = fast::copy_stream(&b[..], &mut *o).unwrap();
            black_box(o.len());
            n
        },
        || {
            let mut o = out.borrow_mut();
            o.clear();
            let n = std::io::copy(&mut &b[..], &mut *o).unwrap();
            black_box(o.len());
            n
        },
    );
}
