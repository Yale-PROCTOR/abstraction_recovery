//! `detect_clone_families` — a DETECTION analyzer for the abstraction_recovery
//! `generics` family (hand-monomorphized copies → one generic core).
//!
//! C lacks generics, so a container is hand-duplicated per element type:
//! `array_int_t { data: *mut i32, size, capacity }`,
//! `array_double_t { data: *mut f64, ... }`, … . This pass clusters structs that
//! share the SAME field names but differ in field types (the element type varies),
//! and reports each cluster as one `generic` candidate: the member types, the
//! field(s) that vary, and the distinct element types (the type parameter).
//!
//! Pure syntactic (`syn`); shared CLI/IO scaffolding is in `analyzer_common`. Emits
//! a JSON array, largest family first:
//!   [{ "file", "function", "kind": "generic", "members": [...],
//!      "varying_fields": [...], "type_params": [...], "score": N }]
//!
//! Usage: `detect_clone_families --crate <crate_dir> [--limit N] [--min-members M]`

use analyzer_common as ac;
use std::collections::BTreeMap;
use std::fs;

fn main() {
    let crate_dir = ac::crate_dir();
    let limit = ac::int_flag("--limit", 20);
    let min_members = ac::int_flag("--min-members", 2).max(2);

    let mut structs: Vec<StructRec> = Vec::new();
    for file in ac::rs_files(&crate_dir.join("src")) {
        let Ok(text) = fs::read_to_string(&file) else { continue };
        let Ok(ast) = syn::parse_file(&text) else { continue };
        let rel = file.strip_prefix(&crate_dir).unwrap_or(&file).to_string_lossy().to_string();
        for item in &ast.items {
            if let syn::Item::Struct(s) = item {
                if let Some(rec) = struct_rec(s, &rel) {
                    structs.push(rec);
                }
            }
        }
    }

    // group by field-NAME signature; a group whose members differ in field TYPES
    // is a monomorphization family (same shape, different element type).
    let mut groups: BTreeMap<Vec<String>, Vec<StructRec>> = BTreeMap::new();
    for s in structs {
        groups.entry(s.field_names()).or_default().push(s);
    }

    let mut fams: Vec<Family> = Vec::new();
    for (_names, members) in groups {
        if members.len() < min_members {
            continue;
        }
        let n = members[0].fields.len();
        let mut varying_fields = Vec::new();
        let mut type_params: Vec<String> = Vec::new();
        for i in 0..n {
            let labels: Vec<&String> = members.iter().map(|m| &m.fields[i].1).collect();
            if labels.iter().any(|l| *l != labels[0]) {
                varying_fields.push(members[0].fields[i].0.clone());
                for m in &members {
                    let t = elem_type(&m.fields[i].1);
                    if !type_params.contains(&t) {
                        type_params.push(t);
                    }
                }
            }
        }
        if varying_fields.is_empty() {
            continue; // identical duplicates -> mechanical dedup (CRAT's job), not here
        }
        fams.push(Family {
            file: members[0].file.clone(),
            representative: members[0].name.clone(),
            members: members.iter().map(|m| m.name.clone()).collect(),
            varying_fields,
            type_params,
        });
    }
    fams.sort_by(|a, b| {
        b.members
            .len()
            .cmp(&a.members.len())
            .then(b.type_params.len().cmp(&a.type_params.len()))
            .then(a.representative.cmp(&b.representative))
    });
    fams.truncate(limit);

    let arr: Vec<serde_json::Value> = fams
        .iter()
        .map(|f| {
            serde_json::json!({
                "file": f.file,
                "function": f.representative,
                "kind": "generic",
                "members": f.members,
                "varying_fields": f.varying_fields,
                "type_params": f.type_params,
                "score": f.members.len(),
            })
        })
        .collect();
    ac::print_json(&arr);
}

struct StructRec {
    name: String,
    file: String,
    fields: Vec<(String, String)>, // (field name, type label)
}
impl StructRec {
    fn field_names(&self) -> Vec<String> {
        self.fields.iter().map(|(n, _)| n.clone()).collect()
    }
}

struct Family {
    file: String,
    representative: String,
    members: Vec<String>,
    varying_fields: Vec<String>,
    type_params: Vec<String>,
}

fn struct_rec(s: &syn::ItemStruct, file: &str) -> Option<StructRec> {
    let syn::Fields::Named(named) = &s.fields else { return None };
    let fields: Vec<(String, String)> = named
        .named
        .iter()
        .filter_map(|f| f.ident.as_ref().map(|id| (id.to_string(), type_label(&f.ty))))
        .collect();
    if fields.is_empty() {
        return None;
    }
    Some(StructRec { name: s.ident.to_string(), file: file.to_string(), fields })
}

/// A stable textual label for a type, enough to tell element types apart:
/// `*mut i32` -> "*i32", `f64` -> "f64", `item_t` -> "item_t".
fn type_label(ty: &syn::Type) -> String {
    match ty {
        syn::Type::Path(p) => p
            .path
            .segments
            .last()
            .map(|s| s.ident.to_string())
            .unwrap_or_else(|| "?".into()),
        syn::Type::Ptr(p) => format!("*{}", type_label(&p.elem)),
        _ => "?".into(),
    }
}

/// The element type inside a (possibly pointer) label: "*item_t" -> "item_t".
fn elem_type(label: &str) -> String {
    label.trim_start_matches('*').to_string()
}
