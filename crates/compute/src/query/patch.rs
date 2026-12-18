//! Server-side Git unified diff patch formatting (`ObjectService.DiffPatch`).
//!
//! Reads changed blobs directly from the repository snapshot in-process via
//! [`Snapshot::load_many`] and formats Git-compatible unified diffs with Myers
//! O(ND) line diffing so blobs never cross the gRPC boundary.

use std::fmt::Write as _;
use std::sync::Arc;

use foldhash::{HashMap, HashMapExt, HashSet, HashSetExt};

use crate::git::object::EntryMode;
use crate::git::oid::{Kind, Oid};
use crate::repo::view::{DenseId, Snapshot};

use super::{ChangedEntry, Error, FileChange, Selection, Similarity};

/// Default per-blob text diff ceiling (8 MiB). Blobs larger than this are
/// emitted as binary-diff placeholders.
pub(crate) const DEFAULT_MAX_BLOB_BYTES: u64 = 8 * 1024 * 1024;

/// Maximum edit distance explored by Myers O(ND) before falling back to a full
/// replace hunk, bounding CPU and trace memory on huge generated files.
const MYERS_MAX_D: usize = 512;

/// Compute a Git-format unified diff patch between `base` and `commit`.
pub(crate) async fn diff_patch(
    snap: &Arc<Snapshot>,
    commit: Oid,
    base: Option<Oid>,
    renames: Option<Similarity>,
    context_lines: usize,
    max_blob_bytes: u64,
) -> Result<Vec<u8>, Error> {
    let limit = if max_blob_bytes == 0 {
        DEFAULT_MAX_BLOB_BYTES
    } else {
        max_blob_bytes
    };
    let diff = super::diff_commit(snap, commit, base, Selection::default(), renames).await?;
    if diff.changes.is_empty() {
        return Ok(Vec::new());
    }

    let mut seen: HashSet<DenseId> = HashSet::new();
    let mut dense_ids: Vec<DenseId> = Vec::new();
    for ch in &diff.changes {
        if let (Some(old), Some(new)) = (ch.old, ch.new)
            && old.oid == new.oid
        {
            continue;
        }
        for side in [ch.old, ch.new].into_iter().flatten() {
            if side.kind == Kind::Blob
                && side.size.unwrap_or(0) <= limit
                && let Some(d) = snap.lookup_kind(&side.oid, Kind::Blob)
                && seen.insert(d)
            {
                dense_ids.push(d);
            }
        }
    }

    let loaded = if dense_ids.is_empty() {
        HashMap::new()
    } else {
        let raw = snap.load_many(dense_ids).await.map_err(Error::Failed)?;
        raw.into_iter()
            .map(|(d, data)| (snap.oid(d), data))
            .collect()
    };

    let changes = diff.changes;
    tokio::task::spawn_blocking(move || format_patch(&changes, &loaded, context_lines, limit))
        .await
        .map_err(|e| Error::Failed(anyhow::anyhow!("diff_patch task failed: {e}")))
}

fn git_mode_str(entry: ChangedEntry) -> &'static str {
    if entry.kind != Kind::Blob {
        return "160000";
    }
    let m = EntryMode(entry.mode);
    if m.is_symlink() {
        "120000"
    } else if m.is_executable() {
        "100755"
    } else {
        "100644"
    }
}

fn short_oid(entry: Option<ChangedEntry>) -> String {
    match entry {
        Some(e) => {
            let hex = e.oid.to_hex();
            hex[..hex.len().min(7)].to_string()
        }
        None => "0000000".to_string(),
    }
}

fn is_binary(data: &[u8]) -> bool {
    let limit = data.len().min(8000);
    data[..limit].contains(&0)
}

fn format_patch(
    changes: &[FileChange],
    blobs: &HashMap<Oid, Arc<Vec<u8>>>,
    context_lines: usize,
    max_blob_bytes: u64,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(changes.len().saturating_mul(256));
    for ch in changes {
        let old_path = ch.old_path.as_deref().unwrap_or(&ch.path);
        let new_path = ch.path.as_slice();
        out.extend_from_slice(b"diff --git a/");
        out.extend_from_slice(old_path);
        out.extend_from_slice(b" b/");
        out.extend_from_slice(new_path);
        out.push(b'\n');

        let old_mode = ch.old.map_or("100644", git_mode_str);
        let new_mode = ch.new.map_or("100644", git_mode_str);

        match (ch.old, ch.new) {
            (None, Some(_)) => {
                let _ = writeln!(out_str(&mut out), "new file mode {new_mode}");
            }
            (Some(_), None) => {
                let _ = writeln!(out_str(&mut out), "deleted file mode {old_mode}");
            }
            (Some(_), Some(_)) => {
                if ch.old_path.is_some() {
                    let _ = writeln!(
                        out_str(&mut out),
                        "similarity index {}%",
                        ch.similarity_percent
                    );
                    out.extend_from_slice(b"rename from ");
                    out.extend_from_slice(old_path);
                    out.push(b'\n');
                    out.extend_from_slice(b"rename to ");
                    out.extend_from_slice(new_path);
                    out.push(b'\n');
                }
                if old_mode != new_mode {
                    let _ = writeln!(out_str(&mut out), "old mode {old_mode}");
                    let _ = writeln!(out_str(&mut out), "new mode {new_mode}");
                }
            }
            (None, None) => continue,
        }

        if let (Some(old), Some(new)) = (ch.old, ch.new)
            && old.oid == new.oid
        {
            continue;
        }

        let old_short = short_oid(ch.old);
        let new_short = short_oid(ch.new);
        out.extend_from_slice(b"index ");
        out.extend_from_slice(old_short.as_bytes());
        out.extend_from_slice(b"..");
        out.extend_from_slice(new_short.as_bytes());
        if ch.old.is_some() && ch.new.is_some() && old_mode == new_mode {
            out.push(b' ');
            out.extend_from_slice(new_mode.as_bytes());
        }
        out.push(b'\n');

        let old_oversized = ch.old.is_some_and(|e| e.size.unwrap_or(0) > max_blob_bytes);
        let new_oversized = ch.new.is_some_and(|e| e.size.unwrap_or(0) > max_blob_bytes);
        let old_bytes: &[u8] = ch
            .old
            .and_then(|e| blobs.get(&e.oid))
            .map_or(&[], |v| v.as_slice());
        let new_bytes: &[u8] = ch
            .new
            .and_then(|e| blobs.get(&e.oid))
            .map_or(&[], |v| v.as_slice());

        if old_oversized || new_oversized || is_binary(old_bytes) || is_binary(new_bytes) {
            out.extend_from_slice(b"Binary files ");
            if ch.old.is_none() {
                out.extend_from_slice(b"/dev/null");
            } else {
                out.extend_from_slice(b"a/");
                out.extend_from_slice(old_path);
            }
            out.extend_from_slice(b" and ");
            if ch.new.is_none() {
                out.extend_from_slice(b"/dev/null");
            } else {
                out.extend_from_slice(b"b/");
                out.extend_from_slice(new_path);
            }
            out.extend_from_slice(b" differ\n");
            continue;
        }

        out.extend_from_slice(b"--- ");
        if ch.old.is_none() {
            out.extend_from_slice(b"/dev/null\n");
        } else {
            out.extend_from_slice(b"a/");
            out.extend_from_slice(old_path);
            out.push(b'\n');
        }
        out.extend_from_slice(b"+++ ");
        if ch.new.is_none() {
            out.extend_from_slice(b"/dev/null\n");
        } else {
            out.extend_from_slice(b"b/");
            out.extend_from_slice(new_path);
            out.push(b'\n');
        }

        write_unified_hunks(&mut out, old_bytes, new_bytes, context_lines);
    }
    out
}

/// Helper adapter to format ASCII headers directly into a `Vec<u8>`.
struct ByteFmt<'a>(&'a mut Vec<u8>);

impl std::fmt::Write for ByteFmt<'_> {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.0.extend_from_slice(s.as_bytes());
        Ok(())
    }
}

fn out_str(buf: &mut Vec<u8>) -> ByteFmt<'_> {
    ByteFmt(buf)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpKind {
    Equal,
    Delete,
    Insert,
}

#[derive(Debug, Clone, Copy)]
struct DiffOp<'a> {
    kind: OpKind,
    line: &'a [u8],
}

fn split_lines_preserve(data: &[u8]) -> Vec<&[u8]> {
    if data.is_empty() {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut start = 0;
    for (i, &b) in data.iter().enumerate() {
        if b == b'\n' {
            lines.push(&data[start..=i]);
            start = i + 1;
        }
    }
    if start < data.len() {
        lines.push(&data[start..]);
    }
    lines
}

fn write_unified_hunks(out: &mut Vec<u8>, old_bytes: &[u8], new_bytes: &[u8], context: usize) {
    let a = split_lines_preserve(old_bytes);
    let b = split_lines_preserve(new_bytes);
    let ops = diff_lines(&a, &b);

    let mut hunks: Vec<(usize, usize)> = Vec::new();
    for (idx, op) in ops.iter().enumerate() {
        if op.kind == OpKind::Equal {
            continue;
        }
        let s = idx.saturating_sub(context);
        let e = (idx + context + 1).min(ops.len());
        if let Some(last) = hunks.last_mut()
            && s <= last.1
        {
            last.1 = e;
        } else {
            hunks.push((s, e));
        }
    }
    if hunks.is_empty() {
        return;
    }

    let mut pos = 0usize;
    let mut old_line = 1usize;
    let mut new_line = 1usize;

    for (start, end) in hunks {
        while pos < start {
            match ops[pos].kind {
                OpKind::Equal => {
                    old_line += 1;
                    new_line += 1;
                }
                OpKind::Delete => old_line += 1,
                OpKind::Insert => new_line += 1,
            }
            pos += 1;
        }
        let mut old_count = 0usize;
        let mut new_count = 0usize;
        for op in &ops[start..end] {
            if op.kind != OpKind::Insert {
                old_count += 1;
            }
            if op.kind != OpKind::Delete {
                new_count += 1;
            }
        }
        let old_start = if old_count == 0 { 0 } else { old_line };
        let new_start = if new_count == 0 { 0 } else { new_line };
        let _ = writeln!(
            out_str(out),
            "@@ -{old_start},{old_count} +{new_start},{new_count} @@"
        );
        for op in &ops[start..end] {
            let prefix = match op.kind {
                OpKind::Equal => b' ',
                OpKind::Delete => b'-',
                OpKind::Insert => b'+',
            };
            out.push(prefix);
            out.extend_from_slice(op.line);
            if !op.line.ends_with(b"\n") {
                out.extend_from_slice(b"\n\\ No newline at end of file\n");
            }
        }
    }
}

/// Line-level shortest edit script using common-affix trimming + Myers O(ND).
fn diff_lines<'a>(a: &[&'a [u8]], b: &[&'a [u8]]) -> Vec<DiffOp<'a>> {
    let mut prefix = 0;
    while prefix < a.len() && prefix < b.len() && a[prefix] == b[prefix] {
        prefix += 1;
    }
    let mut suffix = 0;
    while suffix < a.len() - prefix
        && suffix < b.len() - prefix
        && a[a.len() - 1 - suffix] == b[b.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let mut ops = Vec::with_capacity(a.len() + b.len());
    for &line in &a[..prefix] {
        ops.push(DiffOp {
            kind: OpKind::Equal,
            line,
        });
    }
    let am = &a[prefix..a.len() - suffix];
    let bm = &b[prefix..b.len() - suffix];
    ops.extend(myers_diff(am, bm));
    for &line in &a[a.len() - suffix..] {
        ops.push(DiffOp {
            kind: OpKind::Equal,
            line,
        });
    }
    ops
}

fn replace_all<'a>(a: &[&'a [u8]], b: &[&'a [u8]]) -> Vec<DiffOp<'a>> {
    let mut ops = Vec::with_capacity(a.len() + b.len());
    for &line in a {
        ops.push(DiffOp {
            kind: OpKind::Delete,
            line,
        });
    }
    for &line in b {
        ops.push(DiffOp {
            kind: OpKind::Insert,
            line,
        });
    }
    ops
}

fn myers_diff<'a>(a: &[&'a [u8]], b: &[&'a [u8]]) -> Vec<DiffOp<'a>> {
    let n = a.len();
    let m = b.len();
    if n == 0 || m == 0 {
        return replace_all(a, b);
    }

    let max_d = (n + m).min(MYERS_MAX_D);
    let offset = max_d + 1;
    let width = 2 * offset + 1;
    let mut v = vec![0usize; width];
    let mut trace: Vec<Vec<usize>> = Vec::with_capacity(max_d + 1);

    for d in 0..=max_d {
        trace.push(v.clone());
        let d_isize = isize::try_from(d).unwrap_or(isize::MAX);
        let offset_isize = isize::try_from(offset).unwrap_or(isize::MAX);
        let mut k = -d_isize;
        while k <= d_isize {
            let ki = usize::try_from(k + offset_isize).unwrap_or(0);
            let mut x = if k == -d_isize || (k != d_isize && v[ki - 1] < v[ki + 1]) {
                v[ki + 1]
            } else {
                v[ki - 1] + 1
            };
            let mut y = usize::try_from(isize::try_from(x).unwrap_or(0) - k).unwrap_or(0);
            while x < n && y < m && a[x] == b[y] {
                x += 1;
                y += 1;
            }
            v[ki] = x;
            if x >= n && y >= m {
                return backtrack(a, b, &trace, d, offset);
            }
            k += 2;
        }
    }

    replace_all(a, b)
}

fn backtrack<'a>(
    a: &[&'a [u8]],
    b: &[&'a [u8]],
    trace: &[Vec<usize>],
    d: usize,
    offset: usize,
) -> Vec<DiffOp<'a>> {
    let mut ops = Vec::with_capacity(a.len() + b.len());
    let mut x = a.len();
    let mut y = b.len();
    let offset_isize = isize::try_from(offset).unwrap_or(0);

    for step in (1..=d).rev() {
        let prev = &trace[step];
        let step_isize = isize::try_from(step).unwrap_or(0);
        let k = isize::try_from(x).unwrap_or(0) - isize::try_from(y).unwrap_or(0);
        let ki = usize::try_from(k + offset_isize).unwrap_or(0);
        let prev_k = if k == -step_isize || (k != step_isize && prev[ki - 1] < prev[ki + 1]) {
            k + 1
        } else {
            k - 1
        };
        let prev_ki = usize::try_from(prev_k + offset_isize).unwrap_or(0);
        let prev_x = prev[prev_ki];
        let prev_y = usize::try_from(isize::try_from(prev_x).unwrap_or(0) - prev_k).unwrap_or(0);

        while x > prev_x && y > prev_y {
            x -= 1;
            y -= 1;
            ops.push(DiffOp {
                kind: OpKind::Equal,
                line: a[x],
            });
        }
        if x == prev_x {
            y -= 1;
            ops.push(DiffOp {
                kind: OpKind::Insert,
                line: b[y],
            });
        } else {
            x -= 1;
            ops.push(DiffOp {
                kind: OpKind::Delete,
                line: a[x],
            });
        }
    }

    while x > 0 && y > 0 {
        x -= 1;
        y -= 1;
        ops.push(DiffOp {
            kind: OpKind::Equal,
            line: a[x],
        });
    }
    ops.reverse();
    ops
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn myers_reconstructs_and_is_minimal() {
        let mut seed: u64 = 0x1234_5678_9abc_def0;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            usize::try_from(seed >> 33).unwrap_or(0)
        };
        let alphabet: [&[u8]; 5] = [b"a\n", b"b\n", b"c\n", b"d\n", b"e\n"];
        for _ in 0..300 {
            let n = next() % 30;
            let m = next() % 30;
            let a: Vec<&[u8]> = (0..n).map(|_| alphabet[next() % 5]).collect();
            let b: Vec<&[u8]> = (0..m).map(|_| alphabet[next() % 5]).collect();
            let ops = diff_lines(&a, &b);

            let mut old = Vec::new();
            let mut new = Vec::new();
            let mut edits = 0usize;
            for op in &ops {
                if op.kind != OpKind::Insert {
                    old.push(op.line);
                }
                if op.kind != OpKind::Delete {
                    new.push(op.line);
                }
                if op.kind != OpKind::Equal {
                    edits += 1;
                }
            }
            assert_eq!(old, a);
            assert_eq!(new, b);

            let mut dp = vec![vec![0usize; m + 1]; n + 1];
            for i in (0..n).rev() {
                for j in (0..m).rev() {
                    dp[i][j] = if a[i] == b[j] {
                        dp[i + 1][j + 1] + 1
                    } else {
                        dp[i + 1][j].max(dp[i][j + 1])
                    };
                }
            }
            assert_eq!(edits, n + m - 2 * dp[0][0]);
        }
    }

    #[test]
    fn unified_hunks_handle_no_newline_and_zero_context() {
        let mut out = Vec::new();
        write_unified_hunks(&mut out, b"one\ntwo", b"one\nTWO", 0);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("@@ -2,1 +2,1 @@\n"));
        assert!(text.contains("-two\n\\ No newline at end of file\n"));
        assert!(text.contains("+TWO\n\\ No newline at end of file\n"));
    }
}
