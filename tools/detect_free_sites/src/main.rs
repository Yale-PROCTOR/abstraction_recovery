//! `detect_free_sites` — a DETECTION analyzer for the abstraction_recovery `raii`
//! family (manual `*_free`/`*_destroy` → `impl Drop`).
//!
//! Finds functions that release a heap object — name looks like a destructor
//! (`*_free`/`*_destroy`/`*_release`/`*_dispose`) and/or the body calls
//! `free`/`dealloc`/`drop_in_place`/`*_destroy` on a `*mut T` parameter — records
//! the type `T` they free (the `Drop` candidate) and how many resources each
//! releases, and ranks them by how pervasively the free function is called. In a
//! crate with many destructors an LLM identify scan picks one arbitrarily; this
//! surfaces the owning types deterministically, ranked by impact.
//!
//! Pure syntactic (`syn`); it does not build the crate, and it does NOT prove the
//! object is freed exactly once — ownership safety is left to the LLM (and the
//! planned dynamic malloc/free trace). Emits a JSON array, highest score first:
//!   [{ "file", "function", "kind": "drop", "type", "extern_c": bool,
//!      "call_sites": N, "free_sites": N, "score": N }]
//!
//! Usage: `detect_free_sites --crate <crate_dir> [--limit N]`

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use syn::visit::Visit;

fn main() {
    let (crate_dir, limit) = parse_args();
    let mut calls: HashMap<String, usize> = HashMap::new();
    let mut fns: Vec<FnRec> = Vec::new();
    for file in rs_files(&crate_dir.join("src")) {
        let Ok(text) = fs::read_to_string(&file) else { continue };
        let Ok(ast) = syn::parse_file(&text) else { continue };
        let rel = file.strip_prefix(&crate_dir).unwrap_or(&file).to_string_lossy().to_string();
        CallVisitor(&mut calls).visit_file(&ast);
        for item in &ast.items {
            match item {
                syn::Item::Fn(f) => collect_fn(&f.sig, &f.attrs, &f.block, &rel, &mut fns),
                syn::Item::Impl(im) => {
                    for ii in &im.items {
                        if let syn::ImplItem::Fn(m) = ii {
                            collect_fn(&m.sig, &m.attrs, &m.block, &rel, &mut fns);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mut out: Vec<Candidate> = fns
        .into_iter()
        .filter_map(|f| classify(f, &calls))
        .collect();
    out.sort_by(|a, b| b.score.cmp(&a.score).then(a.function.cmp(&b.function)));
    out.truncate(limit);
    print_json(out);
}

struct FnRec {
    name: String,
    file: String,
    frees_type: Option<String>, // pointee type of the first `*mut T` param
    extern_c: bool,
    free_sites: usize,
    name_is_dtor: bool,
}

struct Candidate {
    file: String,
    function: String,
    freed_type: String,
    extern_c: bool,
    call_sites: usize,
    free_sites: usize,
    score: usize,
}

fn collect_fn(
    sig: &syn::Signature,
    attrs: &[syn::Attribute],
    block: &syn::Block,
    file: &str,
    out: &mut Vec<FnRec>,
) {
    let name = sig.ident.to_string();
    let mut fv = FreeCounter(0);
    fv.visit_block(block);
    out.push(FnRec {
        name: name.clone(),
        file: file.to_string(),
        frees_type: first_ptr_pointee(sig),
        extern_c: sig.abi.is_some() || attrs.iter().any(|a| a.path().is_ident("no_mangle")),
        free_sites: fv.0,
        name_is_dtor: is_dtor_name(&name),
    });
}

/// A `Drop` candidate: a destructor-shaped fn (by name or by freeing in its body)
/// that takes a `*mut T` and releases it.
fn classify(f: FnRec, calls: &HashMap<String, usize>) -> Option<Candidate> {
    let freed_type = f.frees_type?; // must take a `*mut T` (the thing freed)
    // Require a destructor-shaped NAME: a true Drop candidate's purpose is to
    // release the object it is named for. Functions that merely call `free` on
    // error-cleanup temporaries (e.g. `*_add_track`) are NOT destructors -- those
    // error-path frees are the `result`/`?` family's concern, not RAII.
    if !f.name_is_dtor {
        return None;
    }
    let call_sites = calls.get(&f.name).copied().unwrap_or(0);
    Some(Candidate {
        score: call_sites * 3 + f.free_sites,
        file: f.file,
        function: f.name,
        freed_type,
        extern_c: f.extern_c,
        call_sites,
        free_sites: f.free_sites,
    })
}

fn first_ptr_pointee(sig: &syn::Signature) -> Option<String> {
    for arg in &sig.inputs {
        if let syn::FnArg::Typed(pt) = arg {
            if let syn::Type::Ptr(p) = &*pt.ty {
                if let syn::Type::Path(tp) = &*p.elem {
                    return tp.path.segments.last().map(|s| s.ident.to_string());
                }
            }
        }
    }
    None
}

fn is_dtor_name(name: &str) -> bool {
    let n = name.to_lowercase();
    n.ends_with("_free")
        || n.ends_with("_destroy")
        || ["destroy", "release", "dispose", "cleanup", "teardown"]
            .iter()
            .any(|k| n.contains(k))
}

/// Is a callee name a heap release (`free`/`dealloc`/`drop_in_place`/`*_destroy`/
/// `*_free`)?
fn is_free_call(name: &str) -> bool {
    let n = name.to_lowercase();
    n == "free"
        || n == "dealloc"
        || n == "drop_in_place"
        || n == "cfree"
        || n.ends_with("_free")
        || n.ends_with("_destroy")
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

struct FreeCounter(usize);
impl<'ast> Visit<'ast> for FreeCounter {
    fn visit_expr_call(&mut self, c: &'ast syn::ExprCall) {
        if let syn::Expr::Path(p) = &*c.func {
            if let Some(seg) = p.path.segments.last() {
                if is_free_call(&seg.ident.to_string()) {
                    self.0 += 1;
                }
            }
        }
        syn::visit::visit_expr_call(self, c);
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
            "--crate" => { i += 1; if i < args.len() { crate_dir = PathBuf::from(&args[i]); } }
            "--limit" => { i += 1; if i < args.len() { limit = args[i].parse().unwrap_or(20); } }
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
                "kind": "drop",
                "type": c.freed_type,
                "extern_c": c.extern_c,
                "call_sites": c.call_sites,
                "free_sites": c.free_sites,
                "score": c.score,
            })
        })
        .collect();
    println!("{}", serde_json::to_string_pretty(&arr).unwrap_or_else(|_| "[]".into()));
}
