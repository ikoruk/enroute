//! Bounded, streaming POSIX tar/gzip and ZIP archives for `ArchiveTree`.

use std::iter::Peekable;
use std::sync::Arc;
use std::vec::IntoIter;

use anyhow::anyhow;
use async_compression::tokio::write::GzipEncoder;
use bytes::Bytes;
use tokio::io::{AsyncReadExt as _, AsyncWrite, AsyncWriteExt as _, DuplexStream};
use tokio::sync::mpsc;

use crate::git::object::{EntryMode, parse_commit};
use crate::git::oid::{Kind, Oid};
use crate::repo::view::Snapshot;

use super::{BlobItem, Error, load_blobs, revision, root_tree, walk_blobs};

/// Default ceiling on all decoded file contents in one archive.
const DEFAULT_MAX_UNCOMPRESSED_BYTES: u64 = 512 * 1024 * 1024;
/// Encoded bytes carried by one response.
const CHUNK_BYTES: usize = 256 * 1024;
/// Files read in one object-store batch.
const BATCH_FILES: usize = 256;
/// Decoded bytes aimed at by one object-store batch.
const BATCH_BYTES: u64 = 16 * 1024 * 1024;

/// An archive encoding accepted by the RPC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArchiveFormat {
    /// POSIX ustar in a gzip stream.
    TarGz,
    /// ZIP with raw DEFLATE where that is smaller.
    Zip,
}

/// Chunks of an archive, or the failure which ended its encoding.
pub(crate) type ArchiveStream = mpsc::Receiver<Result<Bytes, Error>>;

/// Archive `start`, which may be a commit or a tree, optionally below `path`.
pub(crate) async fn archive_tree(
    snap: &Arc<Snapshot>,
    start: Oid,
    format: ArchiveFormat,
    mut prefix: Vec<u8>,
    path: &[u8],
    max_uncompressed_bytes: u64,
) -> Result<ArchiveStream, Error> {
    validate_prefix(&prefix)?;
    if !prefix.is_empty() && !prefix.ends_with(b"/") {
        prefix.push(b'/');
    }
    revision::path_names(path)?;
    let root = root_tree(snap, start).await?;
    let root = if path.is_empty() {
        root
    } else {
        match revision::entry_at(snap, root, path).await? {
            (tree, Kind::Tree) => tree,
            (oid, kind) => {
                return Err(Error::WrongKind {
                    oid,
                    kind,
                    role: "an archive subtree is a tree",
                });
            }
        }
    };
    let files = walk_blobs(snap, root).await?;
    let limit = if max_uncompressed_bytes == 0 {
        DEFAULT_MAX_UNCOMPRESSED_BYTES
    } else {
        max_uncompressed_bytes
    };
    let mut total = 0u64;
    for file in &files {
        total = total.checked_add(file.size).ok_or_else(|| {
            Error::Exhausted("archive size overflows max_uncompressed_bytes".into())
        })?;
        if total > limit {
            return Err(Error::Exhausted(format!(
                "archive exceeds max_uncompressed_bytes ({limit})"
            )));
        }
    }
    let mtime = commit_mtime(snap, start).await?;
    let snap = Arc::clone(snap);
    let (writer, reader) = tokio::io::duplex(CHUNK_BYTES);
    let (tx, rx) = mpsc::channel(4);
    tokio::spawn(async move {
        let encoder = tokio::spawn(async move {
            match format {
                ArchiveFormat::TarGz => write_tar(writer, &snap, files, prefix, mtime).await,
                ArchiveFormat::Zip => write_zip(writer, &snap, files, prefix).await,
            }
        });
        if !drain_archive(reader, &tx).await {
            encoder.abort();
            return;
        }
        match encoder.await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => drop(tx.send(Err(error)).await),
            Err(error) => drop(
                tx.send(Err(Error::Failed(anyhow!(
                    "archive encoder task failed: {error}"
                ))))
                .await,
            ),
        }
    });
    Ok(rx)
}

async fn drain_archive(mut reader: DuplexStream, tx: &mpsc::Sender<Result<Bytes, Error>>) -> bool {
    let mut buf = vec![0u8; CHUNK_BYTES];
    loop {
        match reader.read(&mut buf).await {
            Ok(0) => return true,
            Ok(n) => {
                let data = buf.get(..n).unwrap_or_default();
                if tx.send(Ok(Bytes::copy_from_slice(data))).await.is_err() {
                    return false;
                }
            }
            Err(error) => {
                drop(tx.send(Err(io_error(error))).await);
                return false;
            }
        }
    }
}

fn validate_prefix(prefix: &[u8]) -> Result<(), Error> {
    if prefix.starts_with(b"/") || prefix.contains(&0) {
        return Err(Error::Invalid(
            "archive prefix must be relative and contain no NUL".into(),
        ));
    }
    if prefix.split(|byte| *byte == b'/').any(|part| part == b"..") {
        return Err(Error::Invalid(
            "archive prefix must not contain `..`".into(),
        ));
    }
    Ok(())
}

async fn commit_mtime(snap: &Arc<Snapshot>, start: Oid) -> Result<u64, Error> {
    let Some(d) = snap.lookup(&start) else {
        return Err(Error::Missing(start));
    };
    if snap.kind(d) != Kind::Commit {
        return Ok(0);
    }
    let data = snap.load(d).await?;
    let commit = parse_commit(&data)?;
    Ok(u64::try_from(commit.committer.seconds.max(0)).unwrap_or(0))
}

fn io_error(error: std::io::Error) -> Error {
    Error::Failed(anyhow!(error).context("archive encoding"))
}

fn archive_path(prefix: &[u8], path: &[u8]) -> Vec<u8> {
    let mut full = Vec::with_capacity(prefix.len().saturating_add(path.len()));
    full.extend_from_slice(prefix);
    full.extend_from_slice(path);
    full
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

async fn write_tar(
    writer: DuplexStream,
    snap: &Arc<Snapshot>,
    files: Vec<BlobItem>,
    prefix: Vec<u8>,
    mtime: u64,
) -> Result<(), Error> {
    let mut output = GzipEncoder::new(writer);
    let mut files = files.into_iter().peekable();
    while files.peek().is_some() {
        let batch = next_batch(&mut files);
        let blobs = load_blobs(snap, &batch).await?;
        for file in batch {
            let data = blobs.get(&file.oid).ok_or(Error::Missing(file.oid))?;
            tar_entry(&mut output, &prefix, &file, data, mtime).await?;
        }
    }
    output.write_all(&[0u8; 1024]).await.map_err(io_error)?;
    output.shutdown().await.map_err(io_error)
}

async fn tar_entry<W: AsyncWrite + Unpin>(
    output: &mut W,
    prefix: &[u8],
    file: &BlobItem,
    data: &[u8],
    mtime: u64,
) -> Result<(), Error> {
    let path = archive_path(prefix, &file.path);
    let mode = EntryMode(file.mode);
    let symlink = mode.is_symlink();
    let file_mode = if symlink {
        0o777
    } else if mode.is_executable() {
        0o755
    } else {
        0o644
    };
    let needs_pax = path.len() > 100 || (symlink && data.len() > 100);
    if needs_pax {
        let mut pax = Vec::new();
        if path.len() > 100 {
            pax.extend(pax_record("path", &path));
        }
        if symlink && data.len() > 100 {
            pax.extend(pax_record("linkpath", data));
        }
        let header = tar_header(b"PaxHeaders/enroute", pax.len(), 0o644, mtime, b'x', b"")?;
        output.write_all(&header).await.map_err(io_error)?;
        write_padded(output, &pax).await?;
    }
    let short_path = if path.len() > 100 {
        b"PaxPath".as_slice()
    } else {
        path.as_slice()
    };
    let (size, contents) = if symlink {
        (0, &[][..])
    } else {
        (data.len(), data)
    };
    let short_link = if data.len() > 100 {
        b"PaxLink".as_slice()
    } else {
        data
    };
    let header = tar_header(
        short_path,
        size,
        file_mode,
        mtime,
        if symlink { b'2' } else { b'0' },
        if symlink { short_link } else { b"" },
    )?;
    output.write_all(&header).await.map_err(io_error)?;
    write_padded(output, contents).await
}

async fn write_padded<W: AsyncWrite + Unpin>(output: &mut W, data: &[u8]) -> Result<(), Error> {
    output.write_all(data).await.map_err(io_error)?;
    let remainder = data.len() % 512;
    if remainder != 0 {
        let padding = [0u8; 512];
        let count = 512usize.saturating_sub(remainder);
        output
            .write_all(padding.get(..count).unwrap_or_default())
            .await
            .map_err(io_error)?;
    }
    Ok(())
}

fn tar_header(
    path: &[u8],
    size: usize,
    mode: u32,
    mtime: u64,
    kind: u8,
    link: &[u8],
) -> Result<[u8; 512], Error> {
    let mut header = [0u8; 512];
    put(&mut header, 0..100, path)?;
    put_octal(&mut header, 100..108, u64::from(mode))?;
    put_octal(&mut header, 108..116, 0)?;
    put_octal(&mut header, 116..124, 0)?;
    put_octal(
        &mut header,
        124..136,
        u64::try_from(size).unwrap_or(u64::MAX),
    )?;
    put_octal(&mut header, 136..148, mtime)?;
    put(&mut header, 148..156, b"        ")?;
    put(&mut header, 156..157, &[kind])?;
    put(&mut header, 157..257, link)?;
    put(&mut header, 257..263, b"ustar\0")?;
    put(&mut header, 263..265, b"00")?;
    put_octal(&mut header, 329..337, 0)?;
    put_octal(&mut header, 337..345, 0)?;
    let checksum: u64 = header.iter().map(|byte| u64::from(*byte)).sum();
    let text = format!("{checksum:06o}\0 ");
    put(&mut header, 148..156, text.as_bytes())?;
    Ok(header)
}

fn put(header: &mut [u8; 512], range: std::ops::Range<usize>, value: &[u8]) -> Result<(), Error> {
    let field = header
        .get_mut(range)
        .ok_or_else(|| Error::Failed(anyhow!("invalid internal tar header field")))?;
    if value.len() > field.len() {
        return Err(Error::Exhausted(
            "an archive path or numeric field exceeds the ustar format".into(),
        ));
    }
    let target = field
        .get_mut(..value.len())
        .ok_or_else(|| Error::Failed(anyhow!("invalid internal tar field length")))?;
    target.copy_from_slice(value);
    Ok(())
}

fn put_octal(
    header: &mut [u8; 512],
    range: std::ops::Range<usize>,
    value: u64,
) -> Result<(), Error> {
    let width = range.end.saturating_sub(range.start).saturating_sub(1);
    let text = format!("{value:0width$o}");
    put(header, range, text.as_bytes())
}

fn pax_record(key: &str, value: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(key.as_bytes());
    body.push(b'=');
    body.extend_from_slice(value);
    body.push(b'\n');
    let mut digits = 1usize;
    loop {
        let length = body.len().saturating_add(digits).saturating_add(1);
        let needed = length.checked_ilog10().map_or(1, |n| {
            usize::try_from(n).unwrap_or(usize::MAX).saturating_add(1)
        });
        if needed == digits {
            let mut record = format!("{length} ").into_bytes();
            record.extend_from_slice(&body);
            return record;
        }
        digits = needed;
    }
}

#[derive(Debug)]
struct CentralEntry {
    name: Vec<u8>,
    crc: u32,
    compressed: u32,
    size: u32,
    method: u16,
    mode: u32,
    offset: u32,
}

async fn write_zip(
    mut writer: DuplexStream,
    snap: &Arc<Snapshot>,
    files: Vec<BlobItem>,
    prefix: Vec<u8>,
) -> Result<(), Error> {
    let mut central = Vec::new();
    let mut offset = 0u64;
    let mut files = files.into_iter().peekable();
    while files.peek().is_some() {
        let batch = next_batch(&mut files);
        let blobs = load_blobs(snap, &batch).await?;
        for file in batch {
            let data = blobs.get(&file.oid).ok_or(Error::Missing(file.oid))?;
            let (written, entry) = zip_local(&prefix, &file, data, offset)?;
            writer.write_all(&written).await.map_err(io_error)?;
            offset = offset.saturating_add(u64::try_from(written.len()).unwrap_or(u64::MAX));
            central.push(entry);
        }
    }
    let central_offset = offset;
    let mut central_size = 0u64;
    for entry in &central {
        let record = zip_central(entry)?;
        central_size = central_size.saturating_add(u64::try_from(record.len()).unwrap_or(u64::MAX));
        writer.write_all(&record).await.map_err(io_error)?;
    }
    let count = u16::try_from(central.len()).map_err(|_error| {
        Error::Exhausted("ZIP64 is required for more than 65535 archive entries".into())
    })?;
    let mut end = Vec::new();
    push_u32(&mut end, 0x0605_4b50);
    push_u16(&mut end, 0);
    push_u16(&mut end, 0);
    push_u16(&mut end, count);
    push_u16(&mut end, count);
    push_u32(&mut end, zip32(central_size, "central directory")?);
    push_u32(&mut end, zip32(central_offset, "central directory offset")?);
    push_u16(&mut end, 0);
    writer.write_all(&end).await.map_err(io_error)?;
    writer.shutdown().await.map_err(io_error)
}

fn zip32(value: u64, what: &str) -> Result<u32, Error> {
    u32::try_from(value)
        .map_err(|_error| Error::Exhausted(format!("ZIP64 is required for this {what}")))
}

fn zip_local(
    prefix: &[u8],
    file: &BlobItem,
    data: &[u8],
    offset: u64,
) -> Result<(Vec<u8>, CentralEntry), Error> {
    let path = archive_path(prefix, &file.path);
    let name = String::from_utf8_lossy(&path).into_owned().into_bytes();
    let name_len = u16::try_from(name.len())
        .map_err(|_error| Error::Exhausted("a ZIP path exceeds 65535 bytes".into()))?;
    let mode = EntryMode(file.mode);
    let symlink = mode.is_symlink();
    let unix_mode = if symlink {
        0o120_777
    } else if mode.is_executable() {
        0o100_755
    } else {
        0o100_644
    };
    let crc = crc32fast::hash(data);
    let compressed = if symlink {
        Vec::new()
    } else {
        sirocco::compress(
            sirocco::Format::Deflate,
            sirocco::deflate::Level::DEFAULT,
            data,
        )
    };
    let deflate = !symlink && compressed.len() < data.len();
    let method = if deflate { 8 } else { 0 };
    let contents = if deflate { compressed.as_slice() } else { data };
    let size = zip32(u64::try_from(data.len()).unwrap_or(u64::MAX), "file")?;
    let compressed_size = zip32(
        u64::try_from(contents.len()).unwrap_or(u64::MAX),
        "compressed file",
    )?;
    let mut out = Vec::new();
    push_u32(&mut out, 0x0403_4b50);
    push_u16(&mut out, if deflate { 20 } else { 10 });
    push_u16(&mut out, 0x0800);
    push_u16(&mut out, method);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0x0021);
    push_u32(&mut out, crc);
    push_u32(&mut out, compressed_size);
    push_u32(&mut out, size);
    push_u16(&mut out, name_len);
    push_u16(&mut out, 0);
    out.extend_from_slice(&name);
    out.extend_from_slice(contents);
    Ok((
        out,
        CentralEntry {
            name,
            crc,
            compressed: compressed_size,
            size,
            method,
            mode: unix_mode,
            offset: zip32(offset, "local header offset")?,
        },
    ))
}

fn zip_central(entry: &CentralEntry) -> Result<Vec<u8>, Error> {
    let name_len = u16::try_from(entry.name.len())
        .map_err(|_error| Error::Exhausted("a ZIP path exceeds 65535 bytes".into()))?;
    let mut out = Vec::new();
    push_u32(&mut out, 0x0201_4b50);
    push_u16(&mut out, 0x0314);
    push_u16(&mut out, if entry.method == 8 { 20 } else { 10 });
    push_u16(&mut out, 0x0800);
    push_u16(&mut out, entry.method);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0x0021);
    push_u32(&mut out, entry.crc);
    push_u32(&mut out, entry.compressed);
    push_u32(&mut out, entry.size);
    push_u16(&mut out, name_len);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0);
    push_u16(&mut out, 0);
    push_u32(&mut out, entry.mode << 16);
    push_u32(&mut out, entry.offset);
    out.extend_from_slice(&entry.name);
    Ok(out)
}

fn push_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use super::*;
    use crate::query::revision::tests::{git, snapshot_of};

    fn run_git(dir: &std::path::Path, args: &[&str]) {
        let result = git(dir, args);
        assert_eq!(result, Some(String::new()), "git {args:?}");
    }

    fn fixture(dir: &std::path::Path) {
        run_git(dir, &["init", "-q", "-b", "main", "--object-format=sha1"]);
        std::fs::write(dir.join("hello.txt"), b"hello hello hello hello\n").unwrap();
        std::fs::create_dir(dir.join("dir")).unwrap();
        std::fs::write(dir.join("dir/link-target"), b"target\n").unwrap();
        let long_target = "a/very/long/target/".repeat(8);
        std::os::unix::fs::symlink(long_target, dir.join("dir/link")).unwrap();
        let long_dir = "a-very-long-directory-name-that-needs-pax".repeat(3);
        let nested = dir.join(&long_dir);
        std::fs::create_dir(&nested).unwrap();
        std::fs::write(
            nested.join("a-long-file-name-that-is-over-one-hundred-bytes-in-total.txt"),
            b"long\n",
        )
        .unwrap();
        std::fs::write(dir.join("run.sh"), b"#!/bin/sh\necho ok\n").unwrap();
        let mut permissions = std::fs::metadata(dir.join("run.sh")).unwrap().permissions();
        std::os::unix::fs::PermissionsExt::set_mode(&mut permissions, 0o755);
        std::fs::set_permissions(dir.join("run.sh"), permissions).unwrap();
        run_git(dir, &["add", "."]);
        run_git(dir, &["commit", "-qm", "files"]);
    }

    async fn collect(mut stream: ArchiveStream) -> Vec<u8> {
        let mut out = Vec::new();
        while let Some(chunk) = stream.recv().await {
            out.extend_from_slice(&chunk.unwrap());
        }
        out
    }

    fn u16_at(data: &[u8], offset: usize) -> Option<u16> {
        Some(u16::from_le_bytes(
            data.get(offset..offset.checked_add(2)?)?.try_into().ok()?,
        ))
    }

    fn u32_at(data: &[u8], offset: usize) -> Option<u32> {
        Some(u32::from_le_bytes(
            data.get(offset..offset.checked_add(4)?)?.try_into().ok()?,
        ))
    }

    fn extraction_flag(program: &str) -> &'static str {
        if program == "tar" { "-C" } else { "-d" }
    }

    #[test]
    fn tar_headers_have_a_ustar_magic_and_valid_checksum() {
        let header = tar_header(b"file.txt", 4, 0o644, 1_234, b'0', b"").unwrap();
        assert_eq!(header.get(257..263), Some(b"ustar\0".as_slice()));
        let text = std::str::from_utf8(header.get(148..154).unwrap()).unwrap();
        let expected = u64::from_str_radix(text.trim(), 8).unwrap();
        let actual: u64 = header
            .iter()
            .enumerate()
            .map(|(index, byte)| {
                if (148..156).contains(&index) {
                    32
                } else {
                    u64::from(*byte)
                }
            })
            .sum();
        assert_eq!(actual, expected);
    }

    #[test]
    fn zip_deflates_and_records_the_uncompressed_crc() {
        let data = b"compressible compressible compressible compressible\n";
        let file = BlobItem {
            path: b"hello.txt".to_vec(),
            oid: Oid::from_hex_exact(b"0000000000000000000000000000000000000000").unwrap(),
            mode: 0o100_644,
            size: u64::try_from(data.len()).unwrap(),
        };
        let (encoded, central) = zip_local(b"prefix/", &file, data, 0).unwrap();
        assert_eq!(u16_at(&encoded, 8), Some(8));
        assert_eq!(u32_at(&encoded, 14), Some(crc32fast::hash(data)));
        assert_eq!(central.method, 8);
        let name = usize::from(u16_at(&encoded, 26).unwrap());
        let extra = usize::from(u16_at(&encoded, 28).unwrap());
        let start = 30usize.saturating_add(name).saturating_add(extra);
        let end = start.saturating_add(central.compressed.try_into().unwrap());
        let compressed = encoded.get(start..end).unwrap_or_default();
        let decoded =
            sirocco::decompress(sirocco::Format::Deflate, compressed, data.len() + 1).unwrap();
        assert_eq!(decoded, data);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn tar_gzip_and_zip_extract_long_paths_modes_and_symlinks() {
        let work = tempfile::tempdir().unwrap();
        fixture(work.path());
        let (_store, snap) = snapshot_of(work.path()).await;
        let tip = Oid::from_hex_exact(
            git(work.path(), &["rev-parse", "main"])
                .unwrap()
                .trim()
                .as_bytes(),
        )
        .unwrap();

        for (format, extension, program, args) in [
            (ArchiveFormat::TarGz, "tar.gz", "tar", vec!["-xzf"]),
            (ArchiveFormat::Zip, "zip", "unzip", vec!["-qq"]),
        ] {
            let stream = archive_tree(&snap, tip, format, b"repo-v1".to_vec(), b"", 0)
                .await
                .unwrap();
            let encoded = collect(stream).await;
            let archive = work.path().join(format!("archive.{extension}"));
            std::fs::write(&archive, encoded).unwrap();
            let destination = work.path().join(format!("out-{extension}"));
            std::fs::create_dir(&destination).unwrap();
            let output = Command::new(program)
                .args(args)
                .arg(&archive)
                .arg(extraction_flag(program))
                .arg(&destination)
                .output()
                .unwrap();
            assert!(output.status.success(), "{program}: {output:?}");
            let root = destination.join("repo-v1");
            assert_eq!(
                std::fs::read(root.join("hello.txt")).unwrap(),
                b"hello hello hello hello\n"
            );
            assert_eq!(
                std::fs::read(root.join("dir/link-target")).unwrap(),
                b"target\n"
            );
            assert!(
                std::fs::symlink_metadata(root.join("dir/link"))
                    .unwrap()
                    .file_type()
                    .is_symlink()
            );
            let mode = std::os::unix::fs::PermissionsExt::mode(
                &std::fs::metadata(root.join("run.sh"))
                    .unwrap()
                    .permissions(),
            );
            assert_eq!(mode & 0o111, 0o111);
            let long_dir = "a-very-long-directory-name-that-needs-pax".repeat(3);
            assert_eq!(
                std::fs::read(
                    root.join(long_dir)
                        .join("a-long-file-name-that-is-over-one-hundred-bytes-in-total.txt")
                )
                .unwrap(),
                b"long\n"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn archive_validates_prefixes_subtrees_and_size_limits() {
        let work = tempfile::tempdir().unwrap();
        fixture(work.path());
        let (_store, snap) = snapshot_of(work.path()).await;
        let tip = Oid::from_hex_exact(
            git(work.path(), &["rev-parse", "main"])
                .unwrap()
                .trim()
                .as_bytes(),
        )
        .unwrap();
        for prefix in ["/absolute", "bad/../prefix", "nul\0prefix"] {
            let result = archive_tree(
                &snap,
                tip,
                ArchiveFormat::Zip,
                prefix.as_bytes().to_vec(),
                b"",
                0,
            )
            .await;
            assert!(matches!(result, Err(Error::Invalid(_))), "{prefix:?}");
        }
        let result = archive_tree(&snap, tip, ArchiveFormat::Zip, Vec::new(), b"", 1).await;
        assert!(matches!(result, Err(Error::Exhausted(_))));

        let stream = archive_tree(&snap, tip, ArchiveFormat::TarGz, b"sub".to_vec(), b"dir", 0)
            .await
            .unwrap();
        let encoded = collect(stream).await;
        let archive = work.path().join("subtree.tar.gz");
        std::fs::write(&archive, encoded).unwrap();
        let output = Command::new("tar")
            .arg("-tzf")
            .arg(&archive)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let names = String::from_utf8(output.stdout).unwrap();
        assert!(
            names.lines().any(|name| name == "sub/link-target"),
            "{names}"
        );
        assert!(
            !names.lines().any(|name| name.contains("hello.txt")),
            "{names}"
        );
    }
}
