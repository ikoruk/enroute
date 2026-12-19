//! First-parent line attribution for `ObjectService.BlameFile`.

use std::sync::Arc;

use anyhow::anyhow;

use crate::git::object::EntryMode;
use crate::git::oid::{Kind, Oid};
use crate::repo::graph::first_parents;
use crate::repo::view::Snapshot;

use super::patch::{OpKind, diff_lines_complete};
use super::{
    CommitDetails, Error, blocking, commit_details, entries_at, not_a_commit, revision, unique,
};

/// The default largest blob blamed.
const DEFAULT_MAX_BLOB_BYTES: u64 = 8 * 1024 * 1024;
/// The default number of first-parent commits examined.
const DEFAULT_MAX_COMMITS: u32 = 5_000;
/// A request cannot make a blame walk unbounded.
const MAX_COMMITS: u32 = 50_000;

/// Lines attributed to one contiguous run in the originating version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BlameRange {
    /// One-based line number in the requested version.
    pub start_line: u32,
    /// Number of target lines in this run.
    pub line_count: u32,
    /// Commit which introduced the run.
    pub commit_id: Oid,
    /// One-based first line in the originating version.
    pub orig_start_line: u32,
    /// Path in the originating commit.
    pub orig_path: Vec<u8>,
    /// Whether the walk's budget, rather than history, ended attribution.
    pub boundary: bool,
}

/// A completed blame.
#[derive(Debug, Clone, Default)]
pub(crate) struct Blame {
    /// Compact ranges ordered by target line.
    pub ranges: Vec<BlameRange>,
    /// Metadata for each distinct blamed commit.
    pub commits: Vec<CommitDetails>,
    /// Total lines in the requested version, including unselected ones.
    pub total_lines: u32,
    /// Whether the commit budget left lines at a boundary.
    pub truncated: bool,
}

#[derive(Debug, Clone)]
struct Line {
    current: u32,
    target: u32,
    commit: Option<Oid>,
    original: u32,
    boundary: bool,
}

impl Line {
    fn new(line: u32) -> Self {
        Self {
            current: line,
            target: line,
            commit: None,
            original: line,
            boundary: false,
        }
    }

    fn pending(&self) -> bool {
        self.commit.is_none()
    }
}

/// Attribute the selected lines of `path` at `commit`.
pub(crate) async fn blame_file(
    snap: &Arc<Snapshot>,
    commit: Oid,
    path: &[u8],
    start_line: u32,
    end_line: u32,
    max_commits: u32,
    max_blob_bytes: u64,
) -> Result<Blame, Error> {
    if path.is_empty() {
        return Err(Error::Invalid("path is required".into()));
    }
    if start_line > 0 && end_line > 0 && end_line < start_line {
        return Err(Error::Invalid("end_line is before start_line".into()));
    }
    let names = revision::path_names(path)?;
    let limit = if max_blob_bytes == 0 {
        DEFAULT_MAX_BLOB_BYTES
    } else {
        max_blob_bytes
    };
    let budget = if max_commits == 0 {
        DEFAULT_MAX_COMMITS
    } else {
        max_commits.min(MAX_COMMITS)
    };
    let budget = usize::try_from(budget).unwrap_or(usize::MAX);
    let walk = budget.saturating_add(1);
    let walked = blocking(snap, move |s| match s.lookup_kind(&commit, Kind::Commit) {
        Some(d) => first_parents(s, d, walk),
        None => Ok(Vec::new()),
    })
    .await?;
    if walked.is_empty() {
        return Err(not_a_commit(snap, commit, "a blame starts at a commit"));
    }
    // The extra commit is compared with, but not itself walked. That lets the
    // last in-budget commit distinguish an addition from a budget boundary.
    let at = entries_at(snap, &walked, &names).await?;
    let target = at
        .first()
        .and_then(|entry| *entry)
        .ok_or_else(|| Error::NoPath(String::from_utf8_lossy(path).into_owned()))?;
    ensure_blob(target)?;
    let mut current = read_blob(snap, target.0, limit).await?;
    let total = split_lines(&current).len();
    let total_lines = u32::try_from(total).unwrap_or(u32::MAX);
    let mut lines = selected_lines(total_lines, start_line, end_line);
    if lines.is_empty() {
        return Ok(Blame {
            total_lines,
            ..Blame::default()
        });
    }

    let mut index = 0usize;
    while index < budget && lines.iter().any(Line::pending) {
        let dense = walked
            .get(index)
            .copied()
            .ok_or_else(|| Error::Failed(anyhow!("blame walk lost its current commit")))?;
        let here = snap.oid(dense);
        let Some(_parent) = walked.get(index + 1).copied() else {
            attribute_remaining(&mut lines, here, false);
            break;
        };
        let parent_entry = at.get(index + 1).and_then(|entry| *entry);
        let Some(parent_entry) = parent_entry.filter(|entry| is_blob(*entry)) else {
            attribute_remaining(&mut lines, here, false);
            break;
        };
        let here_entry = at
            .get(index)
            .and_then(|entry| *entry)
            .ok_or_else(|| Error::Failed(anyhow!("blame lost the current path")))?;
        if here_entry.0 == parent_entry.0 {
            index += 1;
            continue;
        }
        ensure_blob(parent_entry)?;
        let older = read_blob(snap, parent_entry.0, limit).await?;
        align_lines(&mut lines, &older, &current, here);
        current = older;
        index += 1;
    }

    let truncated = lines.iter().any(Line::pending);
    if truncated {
        let boundary = walked
            .get(budget.saturating_sub(1))
            .map(|d| snap.oid(*d))
            .ok_or_else(|| Error::Failed(anyhow!("blame walk has no boundary")))?;
        attribute_remaining(&mut lines, boundary, true);
    }
    let ranges = compact_ranges(lines, path);
    let commits = blame_commits(snap, &ranges).await?;
    Ok(Blame {
        ranges,
        commits,
        total_lines,
        truncated,
    })
}

async fn blame_commits(
    snap: &Arc<Snapshot>,
    ranges: &[BlameRange],
) -> Result<Vec<CommitDetails>, Error> {
    let ids = unique(ranges.iter().map(|range| range.commit_id));
    let dense = ids
        .iter()
        .map(|oid| {
            snap.lookup_kind(oid, Kind::Commit)
                .ok_or(Error::Missing(*oid))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let loaded = snap.load_many(dense).await?;
    let mut commits = Vec::with_capacity(ids.len());
    for oid in ids {
        let d = snap
            .lookup_kind(&oid, Kind::Commit)
            .ok_or(Error::Missing(oid))?;
        let data = loaded
            .get(&d)
            .ok_or_else(|| Error::Failed(anyhow!("commit {oid} was not read")))?;
        commits.push(commit_details(oid, data)?);
    }
    Ok(commits)
}

fn is_blob(entry: (Oid, u32)) -> bool {
    EntryMode(entry.1).kind() == Some(Kind::Blob)
}

fn ensure_blob(entry: (Oid, u32)) -> Result<(), Error> {
    if is_blob(entry) {
        Ok(())
    } else {
        Err(Error::Invalid(format!(
            "{} is not a blob, and blame reads one",
            entry.0
        )))
    }
}

async fn read_blob(snap: &Arc<Snapshot>, oid: Oid, limit: u64) -> Result<Arc<Vec<u8>>, Error> {
    let d = snap
        .lookup_kind(&oid, Kind::Blob)
        .ok_or(Error::Missing(oid))?;
    if snap.size(d) > limit {
        return Err(Error::Invalid(format!(
            "blob {oid} exceeds max_blob_bytes ({limit})"
        )));
    }
    let data = snap.load(d).await?;
    if is_binary(&data) {
        return Err(Error::Invalid(format!("blob {oid} is binary")));
    }
    Ok(data)
}

fn is_binary(data: &[u8]) -> bool {
    data.get(..data.len().min(8_000))
        .unwrap_or(data)
        .contains(&0)
}

fn split_lines(data: &[u8]) -> Vec<&[u8]> {
    data.split_inclusive(|byte| *byte == b'\n').collect()
}

fn selected_lines(total: u32, start: u32, end: u32) -> Vec<Line> {
    let first = start.max(1);
    let last = if end == 0 { total } else { end.min(total) };
    if first > last {
        return Vec::new();
    }
    (first..=last).map(Line::new).collect()
}

fn attribute_remaining(lines: &mut [Line], commit: Oid, boundary: bool) {
    for line in lines.iter_mut().filter(|line| line.pending()) {
        line.commit = Some(commit);
        line.original = line.current;
        line.boundary = boundary;
    }
}

/// Map pending current-version lines through a parent-to-current diff.
fn align_lines(lines: &mut [Line], older: &[u8], newer: &[u8], commit: Oid) {
    let old_lines = split_lines(older);
    let new_lines = split_lines(newer);
    let ops = diff_lines_complete(&old_lines, &new_lines);
    let mut old_line = 1u32;
    let mut new_line = 1u32;
    let mut next = 0usize;
    for op in ops {
        match op.kind {
            OpKind::Delete => {
                old_line = old_line.saturating_add(1);
                continue;
            }
            OpKind::Equal | OpKind::Insert => {}
        }
        while lines
            .get(next)
            .is_some_and(|line| !line.pending() || line.current < new_line)
        {
            next += 1;
        }
        while let Some(line) = lines.get_mut(next) {
            if !line.pending() {
                next += 1;
                continue;
            }
            if line.current != new_line {
                break;
            }
            map_line(line, op.kind, commit, old_line, new_line);
            next += 1;
        }
        if op.kind == OpKind::Equal {
            old_line = old_line.saturating_add(1);
        }
        new_line = new_line.saturating_add(1);
    }
}

fn map_line(line: &mut Line, op: OpKind, commit: Oid, old_line: u32, new_line: u32) {
    if !line.pending() {
        return;
    }
    if op == OpKind::Insert {
        line.commit = Some(commit);
        line.original = new_line;
    } else {
        line.current = old_line;
    }
}

fn compact_ranges(lines: Vec<Line>, path: &[u8]) -> Vec<BlameRange> {
    let mut ranges: Vec<BlameRange> = Vec::new();
    for line in lines {
        let Some(commit) = line.commit else {
            continue;
        };
        let extends = ranges.last_mut().is_some_and(|last| {
            if last.commit_id == commit
                && last.boundary == line.boundary
                && last.start_line.saturating_add(last.line_count) == line.target
                && last.orig_start_line.saturating_add(last.line_count) == line.original
            {
                last.line_count = last.line_count.saturating_add(1);
                true
            } else {
                false
            }
        });
        if !extends {
            ranges.push(BlameRange {
                start_line: line.target,
                line_count: 1,
                commit_id: commit,
                orig_start_line: line.original,
                orig_path: path.to_vec(),
                boundary: line.boundary,
            });
        }
    }
    ranges
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::query::revision::tests::{git, snapshot_of};

    fn run(dir: &Path, args: &[&str]) {
        let result = git(dir, args);
        assert_eq!(result, Some(String::new()), "git {args:?}");
    }

    fn write(dir: &Path, name: &str, data: &[u8]) {
        let path = dir.join(name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, data).unwrap();
    }

    fn commit(dir: &Path, message: &str) {
        run(dir, &["add", "-A", "."]);
        run(dir, &["commit", "-qm", message]);
    }

    fn oid(dir: &Path, revision: &str) -> Oid {
        let hex = git(dir, &["rev-parse", revision]).unwrap();
        Oid::from_hex_exact(hex.trim().as_bytes()).unwrap()
    }

    fn history(dir: &Path) {
        run(dir, &["init", "-q", "-b", "main", "--object-format=sha1"]);
        write(dir, "file.txt", b"one\ntwo\nthree\n");
        commit(dir, "root");
        write(dir, "file.txt", b"zero\none\ntwo\nthree\n");
        commit(dir, "insert");
        write(dir, "file.txt", b"zero\none\nTWO\nthree\n");
        write(dir, "added.txt", b"new\n");
        commit(dir, "replace and add");
        write(dir, "file.txt", b"zero\none\nTWO\n");
        write(dir, "empty.txt", b"");
        write(dir, "binary", b"text\0binary\n");
        commit(dir, "delete");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn blame_tracks_insertions_replacements_deletions_and_additions() {
        let work = tempfile::tempdir().unwrap();
        history(work.path());
        let (_store, snap) = snapshot_of(work.path()).await;
        let root = oid(work.path(), "main~3");
        let insert = oid(work.path(), "main~2");
        let replace = oid(work.path(), "main~1");
        let tip = oid(work.path(), "main");

        let blame = blame_file(&snap, tip, b"file.txt", 0, 0, 0, 0)
            .await
            .unwrap();
        assert_eq!(blame.total_lines, 3);
        assert!(!blame.truncated);
        let got: Vec<_> = blame
            .ranges
            .iter()
            .map(|range| {
                (
                    range.start_line,
                    range.line_count,
                    range.commit_id,
                    range.orig_start_line,
                )
            })
            .collect();
        assert_eq!(
            got,
            vec![(1, 1, insert, 1), (2, 1, root, 1), (3, 1, replace, 3)]
        );
        assert_eq!(blame.commits.len(), 3);

        let added = blame_file(&snap, tip, b"added.txt", 0, 0, 0, 0)
            .await
            .unwrap();
        assert_eq!(added.ranges.len(), 1);
        assert_eq!(added.ranges.first().map(|r| r.commit_id), Some(replace));

        let selected = blame_file(&snap, tip, b"file.txt", 2, 2, 0, 0)
            .await
            .unwrap();
        assert_eq!(selected.total_lines, 3);
        assert_eq!(selected.ranges.len(), 1);
        assert_eq!(
            selected
                .ranges
                .first()
                .map(|r| (r.start_line, r.commit_id, r.orig_start_line)),
            Some((2, root, 1))
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn blame_marks_a_commit_budget_boundary_and_handles_empty_files() {
        let work = tempfile::tempdir().unwrap();
        history(work.path());
        let (_store, snap) = snapshot_of(work.path()).await;
        let tip = oid(work.path(), "main");
        let blame = blame_file(&snap, tip, b"file.txt", 0, 0, 1, 0)
            .await
            .unwrap();
        assert!(blame.truncated);
        assert_eq!(blame.ranges.len(), 1);
        let range = blame.ranges.first().unwrap();
        assert_eq!(
            (range.start_line, range.line_count, range.orig_start_line),
            (1, 3, 1)
        );
        assert_eq!(range.commit_id, tip);
        assert!(range.boundary);

        let added = blame_file(&snap, oid(work.path(), "main~1"), b"added.txt", 0, 0, 1, 0)
            .await
            .unwrap();
        assert!(!added.truncated);
        assert!(!added.ranges.first().unwrap().boundary);
        assert_eq!(
            added.ranges.first().map(|range| range.commit_id),
            Some(oid(work.path(), "main~1"))
        );

        let empty = blame_file(&snap, tip, b"empty.txt", 0, 0, 0, 0)
            .await
            .unwrap();
        assert_eq!(empty.total_lines, 0);
        assert!(empty.ranges.is_empty());
        assert!(empty.commits.is_empty());

        for path in ["", "/file.txt", "../file.txt", "file.txt/.."] {
            let error = blame_file(&snap, tip, path.as_bytes(), 0, 0, 0, 0).await;
            assert!(matches!(error, Err(Error::Invalid(_))), "{path}: {error:?}");
        }
        let error = blame_file(&snap, tip, b"file.txt", 3, 2, 0, 0).await;
        assert!(matches!(error, Err(Error::Invalid(_))));
        let error = blame_file(&snap, tip, b"binary", 0, 0, 0, 0).await;
        assert!(matches!(error, Err(Error::Invalid(_))));
        let error = blame_file(&snap, tip, b"file.txt", 0, 0, 0, 2).await;
        assert!(matches!(error, Err(Error::Invalid(_))));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn blame_skips_completed_lines_when_mapping_pending_lines() {
        let work = tempfile::tempdir().unwrap();
        run(
            work.path(),
            &["init", "-q", "-b", "main", "--object-format=sha1"],
        );
        write(work.path(), "file.txt", b"orig\n");
        commit(work.path(), "original");
        write(work.path(), "file.txt", b"orig\nsecond\n");
        commit(work.path(), "add second");
        write(
            work.path(),
            "file.txt",
            b"new one\nnew two\nnew three\norig\nsecond\n",
        );
        commit(work.path(), "insert three at top");
        let (_store, snap) = snapshot_of(work.path()).await;

        let original = oid(work.path(), "main~2");
        let second = oid(work.path(), "main~1");
        let top = oid(work.path(), "main");
        let blame = blame_file(&snap, top, b"file.txt", 0, 0, 0, 0)
            .await
            .unwrap();
        let got: Vec<_> = blame
            .ranges
            .iter()
            .map(|range| {
                (
                    range.start_line,
                    range.line_count,
                    range.commit_id,
                    range.orig_start_line,
                )
            })
            .collect();
        assert_eq!(
            got,
            vec![(1, 3, top, 1), (4, 1, original, 1), (5, 1, second, 2)]
        );
    }
}
