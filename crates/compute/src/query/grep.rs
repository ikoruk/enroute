//! Sorted, bounded text search over repository trees for `ObjectService.GrepTree`.

use std::iter::Peekable;
use std::sync::Arc;
use std::vec::IntoIter;

use crate::git::oid::Oid;
use crate::repo::view::Snapshot;

use super::{BlobItem, Error, load_blobs, revision, root_tree, walk_blobs};

/// Default largest blob searched.
const DEFAULT_MAX_BLOB_BYTES: u64 = 1024 * 1024;
/// Default total matched lines returned.
const DEFAULT_MAX_MATCHES: u32 = 500;
/// Default matched lines returned from one file.
const DEFAULT_MAX_PER_FILE: u32 = 20;
/// Longest matched-line excerpt returned.
const MAX_LINE_BYTES: usize = 1024;
/// Files read in one object-store batch.
const BATCH_FILES: usize = 256;
/// Decoded bytes aimed at by one object-store batch.
const BATCH_BYTES: u64 = 16 * 1024 * 1024;

/// Resource limits for one tree search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GrepLimits {
    /// Total matched lines, or zero for the default.
    pub matches: u32,
    /// Matched lines per file, or zero for the default.
    pub per_file: u32,
    /// Largest decoded blob to search, or zero for the default.
    pub blob_bytes: u64,
}

/// One matching line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GrepMatch {
    /// Slash-separated path in the tree.
    pub path: String,
    /// One-based line number.
    pub line_number: u32,
    /// UTF-8-safe, bounded line excerpt without its newline.
    pub line: String,
    /// One-based byte offset of the match in `line`.
    pub column: u32,
    /// Byte length of the match in the original line.
    pub match_length: u32,
}

/// A completed tree search.
#[derive(Debug, Clone, Default)]
pub(crate) struct GrepResult {
    /// Matches in sorted path, then line, order.
    pub matches: Vec<GrepMatch>,
    /// Number of non-binary, size-eligible blobs searched.
    pub files_scanned: u32,
    /// Whether a match budget stopped the search.
    pub truncated: bool,
}

/// Search `query` in the eligible text blobs below `start`.
pub(crate) async fn grep_tree(
    snap: &Arc<Snapshot>,
    start: Oid,
    query: &str,
    case_insensitive: bool,
    path_prefix: &[u8],
    limits: GrepLimits,
) -> Result<GrepResult, Error> {
    if query.is_empty() {
        return Err(Error::Invalid("query must not be empty".into()));
    }
    let prefix = normalize_prefix(path_prefix)?;
    let root = root_tree(snap, start).await?;
    let blob_limit = if limits.blob_bytes == 0 {
        DEFAULT_MAX_BLOB_BYTES
    } else {
        limits.blob_bytes
    };
    let total_limit = if limits.matches == 0 {
        DEFAULT_MAX_MATCHES
    } else {
        limits.matches
    };
    let file_limit = if limits.per_file == 0 {
        DEFAULT_MAX_PER_FILE
    } else {
        limits.per_file
    };
    let total_limit = usize::try_from(total_limit).unwrap_or(usize::MAX);
    let files: Vec<BlobItem> = walk_blobs(snap, root)
        .await?
        .into_iter()
        .filter(|file| file.size <= blob_limit && selected(&file.path, &prefix))
        .collect();
    let mut result = GrepResult::default();
    let lowercase_query = query.to_lowercase();
    let mut batches = files.into_iter().peekable();
    while batches.peek().is_some() && !global_limit_dropped(&result, total_limit) {
        let batch = next_batch(&mut batches);
        let blobs = load_blobs(snap, &batch).await?;
        for file in batch {
            let data = blobs.get(&file.oid).ok_or(Error::Missing(file.oid))?;
            if is_binary(data) {
                continue;
            }
            result.files_scanned = result.files_scanned.saturating_add(1);
            let found = scan_file(
                &file,
                data,
                query,
                &lowercase_query,
                case_insensitive,
                file_limit,
                total_limit.saturating_sub(result.matches.len()),
            );
            result.truncated |= found.truncated;
            result.matches.extend(found.matches);
            if global_limit_dropped(&result, total_limit) {
                break;
            }
        }
    }
    Ok(result)
}

fn global_limit_dropped(result: &GrepResult, total_limit: usize) -> bool {
    result.matches.len() >= total_limit && result.truncated
}

fn normalize_prefix(prefix: &[u8]) -> Result<Vec<u8>, Error> {
    if prefix.is_empty() {
        return Ok(Vec::new());
    }
    if prefix.starts_with(b"/") {
        return Err(Error::Invalid("path_prefix must be relative".into()));
    }
    let clean = prefix.strip_suffix(b"/").unwrap_or(prefix);
    revision::path_names(clean)?;
    Ok(clean.to_vec())
}

fn selected(path: &[u8], prefix: &[u8]) -> bool {
    if prefix.is_empty() || path == prefix {
        return true;
    }
    let mut directory = prefix.to_vec();
    directory.push(b'/');
    path.starts_with(&directory)
}

fn next_batch(files: &mut Peekable<IntoIter<BlobItem>>) -> Vec<BlobItem> {
    let mut batch = Vec::new();
    let mut bytes = 0u64;
    loop {
        let full = files.peek().is_some_and(|file| {
            !batch.is_empty()
                && (batch.len() >= BATCH_FILES || bytes.saturating_add(file.size) > BATCH_BYTES)
        });
        if full {
            break;
        }
        let Some(file) = files.next() else {
            break;
        };
        bytes = bytes.saturating_add(file.size);
        batch.push(file);
    }
    batch
}

fn is_binary(data: &[u8]) -> bool {
    data.get(..data.len().min(8_000))
        .unwrap_or(data)
        .contains(&0)
}

struct FileMatches {
    matches: Vec<GrepMatch>,
    truncated: bool,
}

fn scan_file(
    file: &BlobItem,
    data: &[u8],
    query: &str,
    lowercase_query: &str,
    insensitive: bool,
    file_limit: u32,
    remaining: usize,
) -> FileMatches {
    let path = String::from_utf8_lossy(&file.path).into_owned();
    let mut out = FileMatches {
        matches: Vec::new(),
        truncated: false,
    };
    let per_file_limit = usize::try_from(file_limit).unwrap_or(usize::MAX);
    for (index, raw) in data.split_inclusive(|byte| *byte == b'\n').enumerate() {
        let raw = raw.strip_suffix(b"\n").unwrap_or(raw);
        let raw = raw.strip_suffix(b"\r").unwrap_or(raw);
        let text = String::from_utf8_lossy(raw);
        let found = find_match(&text, query, lowercase_query, insensitive);
        let Some((start, length)) = found else {
            continue;
        };
        if out.matches.len() >= per_file_limit || out.matches.len() >= remaining {
            out.truncated = true;
            break;
        }
        let line_number = u32::try_from(index.saturating_add(1)).unwrap_or(u32::MAX);
        out.matches
            .push(format_match(&path, &text, line_number, start, length));
    }
    out
}

fn find_match(
    text: &str,
    query: &str,
    lowercase_query: &str,
    insensitive: bool,
) -> Option<(usize, usize)> {
    if insensitive {
        let lowercase = text.to_lowercase();
        let start = lowercase.find(lowercase_query)?;
        original_span(text, start, lowercase_query.len())
    } else {
        text.find(query).map(|start| (start, query.len()))
    }
}

/// Translate a match in lowercase UTF-8 back to whole source characters.
fn original_span(text: &str, start: usize, length: usize) -> Option<(usize, usize)> {
    let mut spans = Vec::new();
    for (index, ch) in text.char_indices() {
        let lowercase = ch.to_lowercase().to_string();
        let end = index.saturating_add(ch.len_utf8());
        spans.resize(spans.len().saturating_add(lowercase.len()), (index, end));
    }
    let first = spans.get(start).copied()?;
    let last = spans
        .get(start.saturating_add(length).saturating_sub(1))
        .copied()?;
    Some((first.0, last.1.saturating_sub(first.0)))
}

fn format_match(
    path: &str,
    text: &str,
    line_number: u32,
    start: usize,
    length: usize,
) -> GrepMatch {
    let mut from = if start.saturating_add(length) <= MAX_LINE_BYTES {
        0
    } else {
        start.saturating_sub(256)
    };
    while from > 0 && !text.is_char_boundary(from) {
        from = from.saturating_sub(1);
    }
    let mut to = text.len().min(from.saturating_add(MAX_LINE_BYTES));
    while to > from && !text.is_char_boundary(to) {
        to = to.saturating_sub(1);
    }
    let line = text.get(from..to).unwrap_or_default().to_string();
    GrepMatch {
        path: path.to_string(),
        line_number,
        line,
        column: u32::try_from(start.saturating_sub(from).saturating_add(1)).unwrap_or(u32::MAX),
        match_length: u32::try_from(length).unwrap_or(u32::MAX),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::query::revision::tests::{git, snapshot_of};

    fn limits(matches: u32, per_file: u32) -> GrepLimits {
        GrepLimits {
            matches,
            per_file,
            blob_bytes: 0,
        }
    }

    fn fixture(dir: &std::path::Path) {
        assert_eq!(
            git(dir, &["init", "-q", "-b", "main", "--object-format=sha1"]),
            Some(String::new())
        );
        std::fs::create_dir(dir.join("dir")).unwrap();
        std::fs::write(
            dir.join("a.txt"),
            b"Alpha\nneedle one\nNeedle two\nlast NEEDLE\n",
        )
        .unwrap();
        std::fs::write(dir.join("dir/b.txt"), b"needle b\n").unwrap();
        std::fs::write(dir.join("dir/c.bin"), b"needle\0binary\n").unwrap();
        std::fs::write(dir.join("long.txt"), format!("{}needle", "x".repeat(1_400))).unwrap();
        std::fs::write(dir.join("unicode.txt"), "Straße Ä\n").unwrap();
        assert_eq!(git(dir, &["add", "."]), Some(String::new()));
        assert_eq!(git(dir, &["commit", "-qm", "text"]), Some(String::new()));
    }

    fn tip(dir: &std::path::Path) -> Oid {
        Oid::from_hex_exact(git(dir, &["rev-parse", "main"]).unwrap().trim().as_bytes()).unwrap()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn grep_is_sorted_case_sensitive_and_skips_binary_blobs() {
        let work = tempfile::tempdir().unwrap();
        fixture(work.path());
        let (_store, snap) = snapshot_of(work.path()).await;
        let found = grep_tree(&snap, tip(work.path()), "needle", false, b"", limits(0, 0))
            .await
            .unwrap();
        let got: Vec<_> = found
            .matches
            .iter()
            .map(|m| (m.path.as_str(), m.line_number, m.column, m.match_length))
            .collect();
        assert_eq!(
            got,
            vec![
                ("a.txt", 2, 1, 6),
                ("dir/b.txt", 1, 1, 6),
                ("long.txt", 1, 257, 6)
            ]
        );
        assert_eq!(found.files_scanned, 4);
        assert!(!found.truncated);

        let insensitive = grep_tree(
            &snap,
            tip(work.path()),
            "needle",
            true,
            b"a.txt",
            limits(0, 0),
        )
        .await
        .unwrap();
        let lines: Vec<_> = insensitive.matches.iter().map(|m| m.line_number).collect();
        assert_eq!(lines, vec![2, 3, 4]);
        assert_eq!(insensitive.files_scanned, 1);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn grep_applies_prefixes_match_limits_and_utf8_safe_line_truncation() {
        let work = tempfile::tempdir().unwrap();
        fixture(work.path());
        let (_store, snap) = snapshot_of(work.path()).await;
        let tip = tip(work.path());
        let prefix = grep_tree(&snap, tip, "needle", false, b"dir/", limits(0, 0))
            .await
            .unwrap();
        assert_eq!(prefix.matches.len(), 1);
        assert_eq!(
            prefix.matches.first().map(|m| m.path.as_str()),
            Some("dir/b.txt")
        );
        assert_eq!(prefix.files_scanned, 1);

        let limited = grep_tree(&snap, tip, "needle", true, b"a.txt", limits(0, 1))
            .await
            .unwrap();
        assert_eq!(limited.matches.len(), 1);
        assert!(limited.truncated);
        let total = grep_tree(&snap, tip, "needle", true, b"a.txt", limits(2, 0))
            .await
            .unwrap();
        assert_eq!(total.matches.len(), 2);
        assert!(total.truncated);

        let long = grep_tree(&snap, tip, "needle", false, b"long.txt", limits(0, 0))
            .await
            .unwrap();
        let matched = long.matches.first().unwrap();
        assert!(matched.line.len() <= MAX_LINE_BYTES);
        let start = usize::try_from(matched.column - 1).unwrap();
        let end = start.saturating_add(usize::try_from(matched.match_length).unwrap());
        assert_eq!(matched.line.get(start..end), Some("needle"));

        let unicode = grep_tree(&snap, tip, "ä", true, b"unicode.txt", limits(0, 0))
            .await
            .unwrap();
        let matched = unicode.matches.first().unwrap();
        assert_eq!((matched.column, matched.match_length), (9, 2));
        assert_eq!(matched.line.get(8..10), Some("Ä"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn grep_validates_queries_prefixes_and_blob_sizes() {
        let work = tempfile::tempdir().unwrap();
        fixture(work.path());
        let (_store, snap) = snapshot_of(work.path()).await;
        let tip = tip(work.path());
        let error = grep_tree(&snap, tip, "", false, b"", limits(0, 0)).await;
        assert!(matches!(error, Err(Error::Invalid(_))));
        for prefix in ["/dir", "../dir", "dir/../a.txt"] {
            let error =
                grep_tree(&snap, tip, "needle", false, prefix.as_bytes(), limits(0, 0)).await;
            assert!(matches!(error, Err(Error::Invalid(_))), "{prefix}");
        }
        let found = grep_tree(
            &snap,
            tip,
            "needle",
            false,
            b"",
            GrepLimits {
                matches: 0,
                per_file: 0,
                blob_bytes: 2,
            },
        )
        .await
        .unwrap();
        assert!(found.matches.is_empty());
        assert_eq!(found.files_scanned, 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn grep_truncates_only_when_an_extra_match_is_dropped() {
        let work = tempfile::tempdir().unwrap();
        fixture(work.path());
        std::fs::write(work.path().join("exact.txt"), b"needle\nneedle\n").unwrap();
        std::fs::write(work.path().join("extra.txt"), b"needle\nneedle\nneedle\n").unwrap();
        assert_eq!(git(work.path(), &["add", "."]), Some(String::new()));
        assert_eq!(
            git(work.path(), &["commit", "-qm", "match limits"]),
            Some(String::new())
        );
        let (_store, snap) = snapshot_of(work.path()).await;
        let tip = tip(work.path());

        for (limits, path, truncated) in [
            (limits(2, 0), "exact.txt", false),
            (limits(2, 0), "extra.txt", true),
            (limits(0, 2), "exact.txt", false),
            (limits(0, 2), "extra.txt", true),
        ] {
            let found = grep_tree(&snap, tip, "needle", false, path.as_bytes(), limits)
                .await
                .unwrap();
            assert_eq!(found.matches.len(), 2, "{path}");
            assert_eq!(found.truncated, truncated, "{path}");
        }
    }
}
