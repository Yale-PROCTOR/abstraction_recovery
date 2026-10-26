//! Shared scaffolding for the abstraction_recovery detection analyzers
//! (`detect_result_sentinels`, `detect_free_sites`, `detect_clone_families`).
//!
//! Each analyzer's *detection logic* is its own; this crate holds only the
//! boilerplate they'd otherwise duplicate: CLI argument lookup, recursive source
//! discovery, call-site counting (for pervasiveness ranking), and JSON output.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use syn::visit::Visit;

/// The value following `name` on the command line (`--crate foo` -> `Some("foo")`).
pub fn arg_value(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

/// `--crate <dir>` (default the current directory).
pub fn crate_dir() -> PathBuf {
    arg_value("--crate").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."))
}

/// An integer flag like `--limit <n>`, falling back to `default`.
pub fn int_flag(name: &str, default: usize) -> usize {
    arg_value(name).and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Recursively collect `*.rs` files under `dir`, skipping any `target/` directory.
pub fn rs_files(dir: &Path) -> Vec<PathBuf> {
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

/// A `syn` visitor that tallies call-expression callees by their last path
/// segment, into the given map — used to rank candidates by how pervasively a
/// function is called. Use as `CallCounter(&mut map).visit_file(&ast)`.
pub struct CallCounter<'a>(pub &'a mut HashMap<String, usize>);

impl<'ast> Visit<'ast> for CallCounter<'_> {
    fn visit_expr_call(&mut self, c: &'ast syn::ExprCall) {
        if let syn::Expr::Path(p) = &*c.func {
            if let Some(seg) = p.path.segments.last() {
                *self.0.entry(seg.ident.to_string()).or_default() += 1;
            }
        }
        syn::visit::visit_expr_call(self, c);
    }
}

/// Print a slice of JSON values as a pretty array (the analyzers' output format).
pub fn print_json(items: &[serde_json::Value]) {
    println!(
        "{}",
        serde_json::to_string_pretty(items).unwrap_or_else(|_| "[]".into())
    );
}
