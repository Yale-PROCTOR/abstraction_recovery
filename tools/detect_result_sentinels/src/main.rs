//! `detect_result_sentinels` — finds the functions that report errors the C way,
//! so the `result` recovery step can turn them into Rust `Result` / `Option`.
//!
//! ## The problem it solves
//!
//! C has no exceptions, so a function reports failure *through its return value*:
//! it returns a status code (an `*_OK` success / `*_ERR*` failure enum, or a bare
//! `0` / `-1` / errno) that the caller is supposed to check, or it returns a
//! pointer that may be `NULL`. The `result` abstraction rewrites that pattern into
//! idiomatic Rust — `Result<T, E>` threaded with `?`, or `Option<T>`. But first
//! something has to point at *which* functions use the C pattern.
//!
//! In a large crate, many functions return a status code, and the ones that matter
//! most — the core API called all over the crate — are easy to miss or mis-rank by
//! eye (an LLM scan often latches onto some arbitrary, shallow function instead).
//! This tool finds them all mechanically and puts the most-used ones first, so the
//! recovery works on the functions whose conversion cleans up the most code.
//!
//! ## What it does
//!
//! It reads the crate's Rust source *as text* (parsed with `syn`; it never builds
//! the crate) and reports every function that either:
//!   - returns a status / error-code enum          -> kind `result`, or
//!   - returns a pointer that can be `NULL`         -> kind `option`.
//!
//! Each one is scored by how *pervasive* it is — how many places across the crate
//! call it, and how many of those sites check its result — so the highest-leverage
//! functions rank first. The caller (`common.find_result_sentinels`) hands the top
//! few to the model as hints it can't overlook.
//!
//! It only DETECTS; it changes no code. Rewriting a flagged function into
//! `Result` / `Option` is the model's job in the recovery step. The shared CLI /
//! source-walking / JSON scaffolding lives in the `analyzer_common` crate.
//!
//! ## Output
//!
//! A JSON array, highest score first:
//!   [{ "file", "function", "kind": "result"|"option", "error_type",
//!      "extern_c": bool, "call_sites": N, "error_sites": N, "score": N }]
//!
//! Usage: `detect_result_sentinels --crate <crate_dir> [--limit N]`

use analyzer_common as ac;
use std::collections::{HashMap, HashSet};
use std::fs;
use syn::visit::Visit;

fn main() {
    let crate_dir = ac::crate_dir();
    let limit = ac::int_flag("--limit", 20);
    let mut scan = Scan::default();
    for file in ac::rs_files(&crate_dir.join("src")) {
        let Ok(text) = fs::read_to_string(&file) else { continue };
        let Ok(ast) = syn::parse_file(&text) else { continue };
        let rel = file.strip_prefix(&crate_dir).unwrap_or(&file).to_string_lossy().to_string();
        ac::CallCounter(&mut scan.calls).visit_file(&ast);
        for item in &ast.items {
            match item {
                syn::Item::Enum(e) if is_error_enum(e) => {
                    scan.error_enums.insert(e.ident.to_string());
                }
                syn::Item::Fn(f) => scan.record_fn(&f.sig, &f.attrs, &f.block, &rel),
                syn::Item::Impl(im) => {
                    for ii in &im.items {
                        if let syn::ImplItem::Fn(m) = ii {
                            scan.record_fn(&m.sig, &m.attrs, &m.block, &rel);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let arr: Vec<serde_json::Value> = scan
        .rank(limit)
        .iter()
        .map(|c| {
            serde_json::json!({
                "file": c.file,
                "function": c.function,
                "kind": c.kind,
                "error_type": c.error_type,
                "extern_c": c.extern_c,
                "call_sites": c.call_sites,
                "error_sites": c.error_sites,
                "score": c.score,
            })
        })
        .collect();
    ac::print_json(&arr);
}

#[derive(Default)]
struct Scan {
    error_enums: HashSet<String>,
    fns: Vec<FnInfo>,
    calls: HashMap<String, usize>,
}

struct FnInfo {
    name: String,
    file: String,
    ret: Ret,
    extern_c: bool,
    error_sites: usize, // `return` points in the body (≈ error branches)
}

enum Ret {
    Named(String),
    RawPtr,
    Other,
}

struct Candidate {
    file: String,
    function: String,
    kind: &'static str, // "result" | "option"
    error_type: String,
    extern_c: bool,
    call_sites: usize,
    error_sites: usize,
    score: usize,
}

impl Scan {
    fn record_fn(&mut self, sig: &syn::Signature, attrs: &[syn::Attribute], block: &syn::Block, file: &str) {
        let mut rc = ReturnCounter(0);
        rc.visit_block(block);
        self.fns.push(FnInfo {
            name: sig.ident.to_string(),
            file: file.to_string(),
            ret: ret_of(&sig.output),
            extern_c: sig.abi.is_some() || attrs.iter().any(|a| a.path().is_ident("no_mangle")),
            error_sites: rc.0,
        });
    }

    fn rank(&self, limit: usize) -> Vec<Candidate> {
        let mut out: Vec<Candidate> = Vec::new();
        for f in &self.fns {
            let (kind, error_type) = match &f.ret {
                Ret::Named(t) if self.error_enums.contains(t) => ("result", t.clone()),
                Ret::RawPtr if f.extern_c && is_ctor_name(&f.name) => {
                    ("option", "(nullable pointer)".to_string())
                }
                _ => continue,
            };
            let call_sites = self.calls.get(&f.name).copied().unwrap_or(0);
            out.push(Candidate {
                score: call_sites * 3 + f.error_sites,
                file: f.file.clone(),
                function: f.name.clone(),
                kind,
                error_type,
                extern_c: f.extern_c,
                call_sites,
                error_sites: f.error_sites,
            });
        }
        out.sort_by(|a, b| b.score.cmp(&a.score).then(a.function.cmp(&b.function)));
        out.truncate(limit);
        out
    }
}

/// An error/status enum: has an OK-ish variant AND at least one ERR-ish variant.
fn is_error_enum(e: &syn::ItemEnum) -> bool {
    let mut ok = false;
    let mut err = false;
    for v in &e.variants {
        let n = v.ident.to_string().to_uppercase();
        if n == "OK" || n.ends_with("_OK") || n.ends_with("_SUCCESS") {
            ok = true;
        }
        if n.contains("ERR") || n.contains("FAIL") || n.contains("INVALID") {
            err = true;
        }
    }
    ok && err
}

fn ret_of(output: &syn::ReturnType) -> Ret {
    match output {
        syn::ReturnType::Default => Ret::Other,
        syn::ReturnType::Type(_, ty) => match &**ty {
            syn::Type::Path(p) => p
                .path
                .segments
                .last()
                .map(|s| Ret::Named(s.ident.to_string()))
                .unwrap_or(Ret::Other),
            syn::Type::Ptr(_) => Ret::RawPtr,
            _ => Ret::Other,
        },
    }
}

/// A constructor-ish name (so a raw-pointer return is "success or NULL" -> Option).
fn is_ctor_name(name: &str) -> bool {
    let n = name.to_lowercase();
    ["new", "create", "alloc", "make", "build", "init", "dup", "clone", "copy"]
        .iter()
        .any(|k| n.contains(k))
}

/// Counts `return` points in a function body (a proxy for error branches).
struct ReturnCounter(usize);
impl<'ast> Visit<'ast> for ReturnCounter {
    fn visit_expr_return(&mut self, r: &'ast syn::ExprReturn) {
        self.0 += 1;
        syn::visit::visit_expr_return(self, r);
    }
}
