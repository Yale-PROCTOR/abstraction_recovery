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
//! `Result` / `Option` is the model's job in the recovery step.
//!
//! ## Output
//!
//! A JSON array, highest score first:
//!   [{ "file", "function", "kind": "result"|"option", "error_type",
//!      "extern_c": bool, "call_sites": N, "error_sites": N, "score": N }]
//!
//! Usage: `detect_result_sentinels --crate <crate_dir> [--limit N]`

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use syn::visit::Visit;

fn main() {
    let (crate_dir, limit) = parse_args();
    let mut scan = Scan::default();
    for file in rs_files(&crate_dir.join("src")) {
        let Ok(text) = fs::read_to_string(&file) else { continue };
        let Ok(ast) = syn::parse_file(&text) else { continue };
        let rel = file
            .strip_prefix(&crate_dir)
            .unwrap_or(&file)
            .to_string_lossy()
            .to_string();
        // calls anywhere in the file feed the pervasiveness ranking
        CallVisitor(&mut scan.calls).visit_file(&ast);
        for item in &ast.items {
            match item {
                syn::Item::Enum(e) if is_error_enum(e) => {
                    scan.error_enums.insert(e.ident.to_string());
                }
                syn::Item::Fn(f) => scan.record_fn(&f.sig, &f.attrs, &f.block, &rel),
                // functions can also live in inherent impls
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
    print_json(scan.rank(limit));
}

// ---- model ------------------------------------------------------------------

#[derive(Default)]
struct Scan {
    error_enums: HashSet<String>,
    fns: Vec<FnInfo>,
    calls: HashMap<String, usize>, // callee ident -> call count across the crate
}

struct FnInfo {
    name: String,
    file: String,
    ret: Ret,
    extern_c: bool,
    error_sites: usize, // `return` points in the body (≈ error branches)
}

enum Ret {
    Named(String), // last path segment of a named return type
    RawPtr,        // `*mut T` / `*const T`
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
            extern_c: sig.abi.is_some() || has_no_mangle(attrs),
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
            // pervasiveness dominates; internal error branches break ties
            let score = call_sites * 3 + f.error_sites;
            out.push(Candidate {
                file: f.file.clone(),
                function: f.name.clone(),
                kind,
                error_type,
                extern_c: f.extern_c,
                call_sites,
                error_sites: f.error_sites,
                score,
            });
        }
        out.sort_by(|a, b| b.score.cmp(&a.score).then(a.function.cmp(&b.function)));
        out.truncate(limit);
        out
    }
}

// ---- heuristics -------------------------------------------------------------

/// An error/status enum: has an OK-ish variant AND at least one ERR-ish variant
/// (e.g. `cc_stat { CC_OK, CC_ERR_ALLOC, ... }`).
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

fn has_no_mangle(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|a| a.path().is_ident("no_mangle"))
}

/// Does the name look like a constructor (so a raw-pointer return is nullable
/// "success or NULL", i.e. an `Option` candidate)?
fn is_ctor_name(name: &str) -> bool {
    let n = name.to_lowercase();
    ["new", "create", "alloc", "make", "build", "init", "dup", "clone", "copy"]
        .iter()
        .any(|k| n.contains(k))
}

// ---- visitors ---------------------------------------------------------------

struct CallVisitor<'a>(&'a mut HashMap<String, usize>);
impl<'ast> Visit<'ast> for CallVisitor<'_> {
    fn visit_expr_call(&mut self, c: &'ast syn::ExprCall) {
        if let syn::Expr::Path(p) = &*c.func {
            if let Some(seg) = p.path.segments.last() {
                *self.0.entry(seg.ident.to_string()).or_default() += 1;
            }
        }
        syn::visit::visit_expr_call(self, c);
    }
}

struct ReturnCounter(usize);
impl<'ast> Visit<'ast> for ReturnCounter {
    fn visit_expr_return(&mut self, r: &'ast syn::ExprReturn) {
        self.0 += 1;
        syn::visit::visit_expr_return(self, r);
    }
}

// ---- io ---------------------------------------------------------------------

fn parse_args() -> (PathBuf, usize) {
    let args: Vec<String> = std::env::args().collect();
    let mut crate_dir = PathBuf::from(".");
    let mut limit = 20usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--crate" => {
                i += 1;
                if i < args.len() {
                    crate_dir = PathBuf::from(&args[i]);
                }
            }
            "--limit" => {
                i += 1;
                if i < args.len() {
                    limit = args[i].parse().unwrap_or(20);
                }
            }
            _ => {}
        }
        i += 1;
    }
    (crate_dir, limit)
}

fn rs_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = fs::read_dir(&d) else { continue };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                if p.file_name().map(|n| n != "target").unwrap_or(true) {
                    stack.push(p);
                }
            } else if p.extension().map(|x| x == "rs").unwrap_or(false) {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

fn print_json(cands: Vec<Candidate>) {
    let arr: Vec<serde_json::Value> = cands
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
    println!("{}", serde_json::to_string_pretty(&arr).unwrap_or_else(|_| "[]".into()));
}
