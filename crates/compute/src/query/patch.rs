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
            hex.get(..hex.len().min(7)).unwrap_or(&hex).to_string()
        }
        None => "0000000".to_string(),
    }
}

fn is_binary(data: &[u8]) -> bool {
    let limit = data.len().min(8000);
    data.get(..limit).unwrap_or_default().contains(&0)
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

        if !write_change_kind(&mut out, ch, old_path, new_path, old_mode, new_mode) {
            continue;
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

fn write_change_kind(
    out: &mut Vec<u8>,
    change: &FileChange,
    old_path: &[u8],
    new_path: &[u8],
    old_mode: &str,
    new_mode: &str,
) -> bool {
    match (change.old, change.new) {
        (None, Some(_)) => {
            let _written = writeln!(out_str(out), "new file mode {new_mode}");
        }
        (Some(_), None) => {
            let _written = writeln!(out_str(out), "deleted file mode {old_mode}");
        }
        (Some(_), Some(_)) => {
            if change.old_path.is_some() {
                let _written = writeln!(
                    out_str(out),
                    "similarity index {}%",
                    change.similarity_percent
                );
                out.extend_from_slice(b"rename from ");
                out.extend_from_slice(old_path);
                out.push(b'\n');
                out.extend_from_slice(b"rename to ");
                out.extend_from_slice(new_path);
                out.push(b'\n');
            }
            if old_mode != new_mode {
                let _written = writeln!(out_str(out), "old mode {old_mode}");
                let _written = writeln!(out_str(out), "new mode {new_mode}");
            }
        }
        (None, None) => return false,
    }
    true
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
pub(super) enum OpKind {
    Equal,
    Delete,
    Insert,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct DiffOp<'a> {
    pub(super) kind: OpKind,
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
            lines.push(data.get(start..=i).unwrap_or_default());
            start = i + 1;
        }
    }
    if start < data.len() {
        lines.push(data.get(start..).unwrap_or_default());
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
            match ops.get(pos).map_or(OpKind::Equal, |op| op.kind) {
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
        for op in ops.get(start..end).unwrap_or_default() {
            if op.kind != OpKind::Insert {
                old_count += 1;
            }
            if op.kind != OpKind::Delete {
                new_count += 1;
            }
        }
        let old_start = if old_count == 0 { 0 } else { old_line };
        let new_start = if new_count == 0 { 0 } else { new_line };
        let _written = writeln!(
            out_str(out),
            "@@ -{old_start},{old_count} +{new_start},{new_count} @@"
        );
        for op in ops.get(start..end).unwrap_or_default() {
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
pub(super) fn diff_lines<'a>(old: &[&'a [u8]], new: &[&'a [u8]]) -> Vec<DiffOp<'a>> {
    diff_lines_with_limit(old, new, MYERS_MAX_D)
}

/// A complete line alignment, for blame where a replacement fallback would
/// misattribute unchanged lines rather than merely enlarge a patch.
pub(super) fn diff_lines_complete<'a>(old: &[&'a [u8]], new: &[&'a [u8]]) -> Vec<DiffOp<'a>> {
    diff_lines_with_limit(old, new, usize::MAX)
}

fn diff_lines_with_limit<'a>(
    old: &[&'a [u8]],
    new: &[&'a [u8]],
    distance_limit: usize,
) -> Vec<DiffOp<'a>> {
    let prefix = old
        .iter()
        .zip(new.iter())
        .take_while(|(left, right)| left == right)
        .count();
    let suffix = old
        .iter()
        .skip(prefix)
        .rev()
        .zip(new.iter().skip(prefix).rev())
        .take_while(|(left, right)| left == right)
        .count();

    let mut ops = Vec::with_capacity(old.len() + new.len());
    ops.extend(equal_lines(old.get(..prefix).unwrap_or_default()));
    let old_middle = old
        .get(prefix..old.len().saturating_sub(suffix))
        .unwrap_or_default();
    let new_middle = new
        .get(prefix..new.len().saturating_sub(suffix))
        .unwrap_or_default();
    ops.extend(myers_diff(old_middle, new_middle, distance_limit));
    ops.extend(equal_lines(
        old.get(old.len().saturating_sub(suffix)..)
            .unwrap_or_default(),
    ));
    ops
}

fn equal_lines<'a, 'lines>(lines: &'lines [&'a [u8]]) -> impl Iterator<Item = DiffOp<'a>> + 'lines {
    lines.iter().map(|line| DiffOp {
        kind: OpKind::Equal,
        line,
    })
}

fn replace_all<'a>(old: &[&'a [u8]], new: &[&'a [u8]]) -> Vec<DiffOp<'a>> {
    let mut ops = Vec::with_capacity(old.len() + new.len());
    for &line in old {
        ops.push(DiffOp {
            kind: OpKind::Delete,
            line,
        });
    }
    for &line in new {
        ops.push(DiffOp {
            kind: OpKind::Insert,
            line,
        });
    }
    ops
}

fn vector_at(vector: &[usize], index: usize) -> Option<usize> {
    vector.get(index).copied()
}

fn myers_diff<'a>(old: &[&'a [u8]], new: &[&'a [u8]], distance_limit: usize) -> Vec<DiffOp<'a>> {
    if old.is_empty() || new.is_empty() {
        return replace_all(old, new);
    }
    let max_distance = old.len().saturating_add(new.len()).min(distance_limit);
    let offset = max_distance.saturating_add(1);
    let width = offset.saturating_mul(2).saturating_add(1);
    let mut furthest = vec![0usize; width];
    let mut trace = Vec::with_capacity(max_distance.saturating_add(1));

    for distance in 0..=max_distance {
        trace.push(furthest.clone());
        let signed_distance = isize::try_from(distance).unwrap_or(isize::MAX);
        let signed_offset = isize::try_from(offset).unwrap_or(isize::MAX);
        let mut diagonal = -signed_distance;
        while diagonal <= signed_distance {
            let Some(index) = usize::try_from(diagonal + signed_offset).ok() else {
                return replace_all(old, new);
            };
            let (Some(left), Some(right)) = (
                index.checked_sub(1).and_then(|i| vector_at(&furthest, i)),
                vector_at(&furthest, index.saturating_add(1)),
            ) else {
                return replace_all(old, new);
            };
            let mut old_at =
                if diagonal == -signed_distance || (diagonal != signed_distance && left < right) {
                    right
                } else {
                    left.saturating_add(1)
                };
            let mut new_at =
                usize::try_from(isize::try_from(old_at).unwrap_or(isize::MAX) - diagonal)
                    .unwrap_or(0);
            while old.get(old_at) == new.get(new_at) && old_at < old.len() && new_at < new.len() {
                old_at += 1;
                new_at += 1;
            }
            let Some(slot) = furthest.get_mut(index) else {
                return replace_all(old, new);
            };
            *slot = old_at;
            if old_at >= old.len() && new_at >= new.len() {
                return backtrack(old, new, &trace, distance, offset);
            }
            diagonal += 2;
        }
    }
    replace_all(old, new)
}

fn backtrack<'a>(
    old: &[&'a [u8]],
    new: &[&'a [u8]],
    trace: &[Vec<usize>],
    distance: usize,
    offset: usize,
) -> Vec<DiffOp<'a>> {
    let mut ops = Vec::with_capacity(old.len() + new.len());
    let mut old_at = old.len();
    let mut new_at = new.len();
    let signed_offset = isize::try_from(offset).unwrap_or(0);

    for step in (1..=distance).rev() {
        let Some(previous) = trace.get(step) else {
            return replace_all(old, new);
        };
        let signed_step = isize::try_from(step).unwrap_or(0);
        let diagonal = isize::try_from(old_at).unwrap_or(0) - isize::try_from(new_at).unwrap_or(0);
        let Some(index) = usize::try_from(diagonal + signed_offset).ok() else {
            return replace_all(old, new);
        };
        let (Some(left), Some(right)) = (
            index.checked_sub(1).and_then(|i| vector_at(previous, i)),
            vector_at(previous, index.saturating_add(1)),
        ) else {
            return replace_all(old, new);
        };
        let previous_diagonal =
            if diagonal == -signed_step || (diagonal != signed_step && left < right) {
                diagonal + 1
            } else {
                diagonal - 1
            };
        let Some(previous_index) = usize::try_from(previous_diagonal + signed_offset).ok() else {
            return replace_all(old, new);
        };
        let Some(previous_old) = vector_at(previous, previous_index) else {
            return replace_all(old, new);
        };
        let previous_new =
            usize::try_from(isize::try_from(previous_old).unwrap_or(0) - previous_diagonal)
                .unwrap_or(0);

        while old_at > previous_old && new_at > previous_new {
            old_at -= 1;
            new_at -= 1;
            let Some(line) = old.get(old_at) else {
                return replace_all(old, new);
            };
            ops.push(DiffOp {
                kind: OpKind::Equal,
                line,
            });
        }
        if old_at == previous_old {
            new_at = new_at.saturating_sub(1);
            let Some(line) = new.get(new_at) else {
                return replace_all(old, new);
            };
            ops.push(DiffOp {
                kind: OpKind::Insert,
                line,
            });
        } else {
            old_at = old_at.saturating_sub(1);
            let Some(line) = old.get(old_at) else {
                return replace_all(old, new);
            };
            ops.push(DiffOp {
                kind: OpKind::Delete,
                line,
            });
        }
    }

    while old_at > 0 && new_at > 0 {
        old_at -= 1;
        new_at -= 1;
        let Some(line) = old.get(old_at) else {
            return replace_all(old, new);
        };
        ops.push(DiffOp {
            kind: OpKind::Equal,
            line,
        });
    }
    ops.reverse();
    ops
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reconstruct<'a>(ops: &[DiffOp<'a>]) -> (Vec<&'a [u8]>, Vec<&'a [u8]>, usize) {
        let mut old = Vec::new();
        let mut new = Vec::new();
        let mut edits = 0usize;
        for op in ops {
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
        (old, new, edits)
    }

    fn lcs_length(old: &[&[u8]], new: &[&[u8]]) -> usize {
        fn inner(
            old: &[&[u8]],
            new: &[&[u8]],
            old_at: usize,
            new_at: usize,
            memo: &mut HashMap<(usize, usize), usize>,
        ) -> usize {
            if old_at == old.len() || new_at == new.len() {
                return 0;
            }
            let key = (old_at, new_at);
            if let Some(length) = memo.get(&key) {
                return *length;
            }
            let length = if old.get(old_at) == new.get(new_at) {
                1 + inner(old, new, old_at + 1, new_at + 1, memo)
            } else {
                inner(old, new, old_at + 1, new_at, memo).max(inner(
                    old,
                    new,
                    old_at,
                    new_at + 1,
                    memo,
                ))
            };
            memo.insert(key, length);
            length
        }
        inner(old, new, 0, 0, &mut HashMap::new())
    }

    #[test]
    fn myers_reconstructs_and_is_minimal() {
        let mut seed: u64 = 0x1234_5678_9abc_def0;
        let mut next = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            usize::try_from(seed >> 33).unwrap_or(0)
        };
        let alphabet: [&[u8]; 5] = [b"a\n", b"b\n", b"c\n", b"d\n", b"e\n"];
        for _ in 0..300 {
            let old_len = next() % 30;
            let new_len = next() % 30;
            let old: Vec<&[u8]> = (0..old_len)
                .map(|_| alphabet.get(next() % 5).copied().unwrap_or(&b"a\n"[..]))
                .collect();
            let new: Vec<&[u8]> = (0..new_len)
                .map(|_| alphabet.get(next() % 5).copied().unwrap_or(&b"a\n"[..]))
                .collect();
            let ops = diff_lines(&old, &new);
            let (reconstructed_old, reconstructed_new, edits) = reconstruct(&ops);
            assert_eq!(reconstructed_old, old);
            assert_eq!(reconstructed_new, new);
            assert_eq!(edits, old_len + new_len - 2 * lcs_length(&old, &new));
        }
    }

    #[test]
    fn complete_alignment_does_not_use_the_patch_fallback_limit() {
        let old = [b"keep\n".as_slice(), b"last\n".as_slice()];
        let mut new = vec![b"insert\n".as_slice(); MYERS_MAX_D + 100];
        new.push(b"keep\n");
        new.push(b"changed\n");
        let ops = diff_lines_complete(&old, &new);
        let (reconstructed_old, reconstructed_new, _) = reconstruct(&ops);
        assert_eq!(reconstructed_old, old);
        assert_eq!(reconstructed_new, new);
        assert!(
            ops.iter()
                .any(|op| op.kind == OpKind::Equal && op.line == b"keep\n")
        );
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
