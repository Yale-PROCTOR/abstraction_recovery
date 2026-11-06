//! `facade_signals` — a FEEDBACK analyzer for abstraction_recovery.
//!
//! A recovery can adopt a Rust abstraction on the surface while keeping the C
//! plumbing underneath: a `Vec` next to a `*mut Node` list it no longer needs,
//! a `malloc`/`free` that the collection should own, raw-pointer dereferences
//! where the safe API would do. The stage turns these counts into a critique
//! for the LLM's refine step. They are signals, not proofs: some raw pointers
//! are required (e.g. to keep a public C struct in sync), which is why they
//! only feed the critique and never gate a recovery.
//!
//! For each file it counts, in both the input crate and the recovered crate:
//!   - `raw_ptr_fields`: struct fields whose type contains a raw pointer;
//!   - `into_from_raw`: calls to `into_raw` / `from_raw`;
//!   - `malloc_free`: calls to, or `extern` declarations of, malloc / free /
//!     calloc / realloc;
//!   - `raw_derefs`: `*expr` dereference expressions;
//!   - `unsafe_in_boundary` / `unsafe_outside_boundary`: `unsafe` blocks, `unsafe
//!     fn`s and `unsafe impl`s, split by whether they sit inside a C-callable
//!     function (`extern "C"` or `#[no_mangle]`). This is a location heuristic:
//!     unsafe inside the boundary is not proven necessary, and a nested `fn`
//!     inside a boundary function is not itself boundary;
//!   - `collections`: the std collections the file uses, by type (`Vec<T>`) or by
//!     expression (`Vec::new()`, `vec![..]`).
//!
//! `newly_adopted` lists the collections the recovered file uses that the input
//! file did not.
//!
//! Pure syntactic (`syn`); it does not build the crate. A file that does not
//! parse is reported with `"parse_ok": false` and zero counts.
//!
//! Usage: `facade_signals --before <crate> --after <crate> [--files a.rs,b.rs]`
//! (paths relative to the crate; default: every `.rs` file in `--after`).
//! Output: `{"files": {"<rel>": {"before": {..}|null, "after": {..}|null,
//! "newly_adopted": [..]}}}`

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use analyzer_common::{arg_value, rs_files};
use serde_json::{json, Value};
use syn::visit::Visit;

/// Std collections a recovery may adopt.
const COLLECTIONS: &[&str] = &[
    "Vec",
    "VecDeque",
    "LinkedList",
    "HashMap",
    "HashSet",
    "BTreeMap",
    "BTreeSet",
    "BinaryHeap",
];

/// C allocation primitives a recovered collection should make unnecessary.
const C_ALLOC: &[&str] = &["malloc", "free", "calloc", "realloc"];

fn main() {
    let (Some(before), Some(after)) = (arg_value("--before"), arg_value("--after")) else {
        eprintln!("usage: facade_signals --before <crate> --after <crate> [--files a.rs,b.rs]");
        std::process::exit(2);
    };
    let (before, after) = (PathBuf::from(before), PathBuf::from(after));
    for dir in [&before, &after] {
        if !dir.is_dir() {
            eprintln!("facade_signals: {}: not a directory", dir.display());
            std::process::exit(2);
        }
    }
    let rels: Vec<String> = match arg_value("--files") {
        Some(list) => list
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect(),
        None => rs_files(&after)
            .iter()
            .filter_map(|p| p.strip_prefix(&after).ok())
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .collect(),
    };

    let mut files = serde_json::Map::new();
    for rel in rels {
        let b = signals_of(&before.join(&rel));
        let a = signals_of(&after.join(&rel));
        let newly: Vec<&String> = match (&b, &a) {
            (Some(b), Some(a)) => a.collections.difference(&b.collections).collect(),
            (None, Some(a)) => a.collections.iter().collect(),
            _ => Vec::new(),
        };
        files.insert(
            rel,
            json!({
                "before": b.as_ref().map(Signals::to_json),
                "after": a.as_ref().map(Signals::to_json),
                "newly_adopted": newly,
            }),
        );
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({ "files": files })).unwrap_or_default()
    );
}

/// Signals for one file, or None if the file does not exist.
fn signals_of(path: &Path) -> Option<Signals> {
    let text = fs::read_to_string(path).ok()?;
    let mut s = Signals {
        parse_ok: true,
        ..Signals::default()
    };
    match syn::parse_file(&text) {
        Ok(ast) => s.visit_file(&ast),
        Err(_) => s.parse_ok = false,
    }
    Some(s)
}

#[derive(Default)]
struct Signals {
    parse_ok: bool,
    raw_ptr_fields: u64,
    into_from_raw: u64,
    malloc_free: u64,
    raw_derefs: u64,
    unsafe_in_boundary: u64,
    unsafe_outside_boundary: u64,
    collections: BTreeSet<String>,
    /// true while visiting the body of a C-callable function
    in_boundary: bool,
}

impl Signals {
    fn to_json(&self) -> Value {
        json!({
            "parse_ok": self.parse_ok,
            "raw_ptr_fields": self.raw_ptr_fields,
            "into_from_raw": self.into_from_raw,
            "malloc_free": self.malloc_free,
            "raw_derefs": self.raw_derefs,
            "unsafe_in_boundary": self.unsafe_in_boundary,
            "unsafe_outside_boundary": self.unsafe_outside_boundary,
            "collections": self.collections,
        })
    }

    fn count_unsafe(&mut self) {
        if self.in_boundary {
            self.unsafe_in_boundary += 1;
        } else {
            self.unsafe_outside_boundary += 1;
        }
    }

    /// Visit a function body with `in_boundary` set for this function alone:
    /// a nested `fn` decides for itself, it does not inherit its parent's.
    fn with_fn(
        &mut self,
        sig: &syn::Signature,
        attrs: &[syn::Attribute],
        visit: impl FnOnce(&mut Self),
    ) {
        let boundary = is_c_callable(sig, attrs);
        if sig.unsafety.is_some() && !boundary {
            self.unsafe_outside_boundary += 1; // an internal `unsafe fn`
        }
        let outer = std::mem::replace(&mut self.in_boundary, boundary);
        visit(self);
        self.in_boundary = outer;
    }

    fn note_collection(&mut self, ident: &syn::Ident) {
        let name = ident.to_string();
        if COLLECTIONS.contains(&name.as_str()) {
            self.collections.insert(name);
        }
    }
}

impl<'ast> Visit<'ast> for Signals {
    fn visit_item_fn(&mut self, f: &'ast syn::ItemFn) {
        self.with_fn(&f.sig, &f.attrs, |s| syn::visit::visit_item_fn(s, f));
    }

    fn visit_impl_item_fn(&mut self, f: &'ast syn::ImplItemFn) {
        self.with_fn(&f.sig, &f.attrs, |s| syn::visit::visit_impl_item_fn(s, f));
    }

    fn visit_item_impl(&mut self, i: &'ast syn::ItemImpl) {
        if i.unsafety.is_some() {
            self.unsafe_outside_boundary += 1; // `unsafe impl`
        }
        syn::visit::visit_item_impl(self, i);
    }

    fn visit_expr_unsafe(&mut self, e: &'ast syn::ExprUnsafe) {
        self.count_unsafe();
        syn::visit::visit_expr_unsafe(self, e);
    }

    fn visit_item_struct(&mut self, s: &'ast syn::ItemStruct) {
        self.raw_ptr_fields += s.fields.iter().filter(|f| has_raw_ptr(&f.ty)).count() as u64;
        syn::visit::visit_item_struct(self, s);
    }

    fn visit_expr_unary(&mut self, e: &'ast syn::ExprUnary) {
        if matches!(e.op, syn::UnOp::Deref(_)) {
            self.raw_derefs += 1;
        }
        syn::visit::visit_expr_unary(self, e);
    }

    fn visit_expr_call(&mut self, c: &'ast syn::ExprCall) {
        if let syn::Expr::Path(p) = &*c.func {
            if let Some(last) = p.path.segments.last() {
                let id = last.ident.to_string();
                if id == "into_raw" || id == "from_raw" {
                    self.into_from_raw += 1;
                }
                if C_ALLOC.contains(&id.as_str()) {
                    self.malloc_free += 1;
                }
            }
        }
        syn::visit::visit_expr_call(self, c);
    }

    fn visit_expr_method_call(&mut self, m: &'ast syn::ExprMethodCall) {
        if m.method == "into_raw" || m.method == "from_raw" {
            self.into_from_raw += 1;
        }
        syn::visit::visit_expr_method_call(self, m);
    }

    fn visit_foreign_item_fn(&mut self, f: &'ast syn::ForeignItemFn) {
        if C_ALLOC.contains(&f.sig.ident.to_string().as_str()) {
            self.malloc_free += 1;
        }
        syn::visit::visit_foreign_item_fn(self, f);
    }

    /// Every path — in a type (`Vec<T>`) or an expression (`Vec::new`) — whose
    /// segments name a collection.
    fn visit_path(&mut self, p: &'ast syn::Path) {
        for seg in &p.segments {
            self.note_collection(&seg.ident);
        }
        syn::visit::visit_path(self, p);
    }

    fn visit_macro(&mut self, m: &'ast syn::Macro) {
        if m.path.is_ident("vec") {
            self.collections.insert("Vec".into());
        }
        syn::visit::visit_macro(self, m);
    }
}

/// `extern "C"` functions and exported (`#[no_mangle]` / `#[export_name]`) ones:
/// the functions C code calls, where some `unsafe` is unavoidable.
fn is_c_callable(sig: &syn::Signature, attrs: &[syn::Attribute]) -> bool {
    let extern_c = matches!(&sig.abi, Some(syn::Abi { name: Some(n), .. }) if n.value() == "C")
        || matches!(&sig.abi, Some(syn::Abi { name: None, .. }));
    let exported = attrs.iter().any(|a| {
        let path = a.path();
        if path.is_ident("no_mangle") || path.is_ident("export_name") {
            return true;
        }
        path.is_ident("unsafe")
            && a.parse_args::<syn::Meta>()
                .map(|m| m.path().is_ident("no_mangle") || m.path().is_ident("export_name"))
                .unwrap_or(false)
    });
    extern_c || exported
}

/// True if the type contains a raw pointer anywhere (`*mut T`, `Option<*mut T>`, …).
fn has_raw_ptr(ty: &syn::Type) -> bool {
    struct Finder(bool);
    impl<'ast> Visit<'ast> for Finder {
        fn visit_type_ptr(&mut self, _: &'ast syn::TypePtr) {
            self.0 = true;
        }
    }
    let mut f = Finder(false);
    f.visit_type(ty);
    f.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn of(src: &str) -> Signals {
        let mut s = Signals {
            parse_ok: true,
            ..Signals::default()
        };
        s.visit_file(&syn::parse_file(src).unwrap());
        s
    }

    #[test]
    fn facade_shape_is_flagged() {
        let s = of(r#"
            use std::collections::BinaryHeap;
            struct Heap { data: BinaryHeap<Entry>, head: *mut Node }
            struct Node { next: Option<*mut Node>, val: i32 }
            struct Entry { val: i32 }
            extern "C" { fn malloc(n: usize) -> *mut u8; fn free(p: *mut u8); }
            fn f(b: Box<Node>) -> i32 { let p = Box::into_raw(b); unsafe { (*p).val } }
        "#);
        assert_eq!(
            (
                s.raw_ptr_fields,
                s.into_from_raw,
                s.malloc_free,
                s.raw_derefs
            ),
            (2, 1, 2, 1)
        );
        assert!(s.collections.contains("BinaryHeap"));
    }

    #[test]
    fn collections_used_through_expressions_and_vec_macro() {
        let s = of("fn f() { let mut x = Vec::new(); x.push(1); let m = std::collections::HashMap::<i32, i32>::with_capacity(4); let v = vec![1]; }");
        assert_eq!(
            s.collections.iter().map(String::as_str).collect::<Vec<_>>(),
            ["HashMap", "Vec"]
        );
    }

    #[test]
    fn unsafe_is_split_by_location_and_nested_fns_decide_for_themselves() {
        let s = of(r#"
            #[no_mangle]
            pub unsafe extern "C" fn api(p: *mut u8) {
                unsafe { *p = 1; }
                fn helper() { unsafe {} }
            }
            unsafe fn internal() {}
            fn safe_looking() { unsafe {} }
            unsafe impl Send for X {}
            struct X;
        "#);
        assert_eq!(s.unsafe_in_boundary, 1); // the block in `api`
                                             // helper's block + internal (unsafe fn) + safe_looking's block + unsafe impl
        assert_eq!(s.unsafe_outside_boundary, 4);
    }

    #[test]
    fn unparsable_file_is_reported_not_skipped() {
        let dir = std::env::temp_dir().join(format!("facade_signals_test_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("bad.rs"), "fn {{ nope").unwrap();
        let s = signals_of(&dir.join("bad.rs")).unwrap();
        assert!(!s.parse_ok);
        assert!(signals_of(&dir.join("missing.rs")).is_none());
    }
}
