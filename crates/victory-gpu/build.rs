//! Stamps the build with its short git commit (`VICTORY_BUILD`), so the
//! statistics HUD names the exact build in screenshots and videos. Falls back
//! to `dev` outside a git checkout; setting `VICTORY_BUILD` overrides it.
//! Runs `git` read-only; writes nothing but cargo directives.

use std::path::Path;
use std::process::Command;

fn git(dir: &str, args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(dir)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?.trim().to_owned();
    (!s.is_empty()).then_some(s)
}

fn watch(dir: &str, git_path: &str) {
    if let Some(p) = git(dir, &["rev-parse", "--git-path", git_path]) {
        let p = Path::new(dir).join(p);
        if p.exists() {
            println!("cargo:rerun-if-changed={}", p.display());
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=VICTORY_BUILD");
    let dir = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".to_owned());
    let stamp = std::env::var("VICTORY_BUILD")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| git(&dir, &["rev-parse", "--short=7", "HEAD"]))
        .unwrap_or_else(|| "dev".to_owned());
    watch(&dir, "HEAD");
    watch(&dir, "packed-refs");
    if let Some(head_ref) = git(&dir, &["symbolic-ref", "-q", "HEAD"]) {
        watch(&dir, &head_ref);
    }
    println!("cargo:rustc-env=VICTORY_BUILD={stamp}");
}
