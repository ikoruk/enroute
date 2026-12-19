//! `PackService`: direct Git pack protocol execution over gRPC for trusted
//! frontends (SSH, `git://`) without HTTP framing or redundant `authorize`
//! hook round trips.

use std::sync::Arc;

use bytes::Bytes;
use futures::{StreamExt as _, TryStreamExt as _};
use tonic::{Request, Response, Status, Streaming};

use enroute_api::api::v1alpha1::pack_service_server::PackService;
use enroute_api::api::v1alpha1::{
    AdvertiseRefsRequest, AdvertiseRefsResponse, PackCaller, PackDataChunk, PackServiceKind,
    ReceivePackRequest, ReceivePackResponse, UploadPackRequest, receive_pack_request,
};

use crate::access::{Access, Hidden, hidden_refs};
use crate::compute::Compute;
use crate::contract::wire::parse_repo;
use crate::git::oid::Oid;
use crate::hooks::PushContext;
use crate::protocol::{self, receive_pack, upload_pack, upload_pack_v0};
use crate::query::RefView;
use crate::repo::serve::FetchArgs;
use crate::repo::view::Snapshot;

use super::{Api, ResponseStream, internal, streamed};

/// Maximum incoming `UploadPack` / `ReceivePack` message size (matches HTTP).
pub(super) const MAX_PACK_MESSAGE_BYTES: usize = 256 << 20;

/// Maximum opaque `PackCaller.context` size (matches the hook contract).
const MAX_CALLER_CONTEXT_BYTES: usize = 8 * 1024;

fn parse_caller(caller: Option<PackCaller>) -> Result<PushContext, Status> {
    let Some(caller) = caller else {
        return Ok(PushContext::default());
    };
    if caller.context.len() > MAX_CALLER_CONTEXT_BYTES {
        return Err(Status::invalid_argument(format!(
            "caller.context exceeds {MAX_CALLER_CONTEXT_BYTES} bytes"
        )));
    }
    Ok(PushContext {
        actor: caller.actor,
        context: caller.context,
    })
}

/// Remove the leading Smart HTTP `# service=...\n0000` prelude from an
/// advertisement produced by [`protocol::advertise_refs`].
fn strip_smart_http_prelude(body: Vec<u8>) -> Vec<u8> {
    if body.len() < 8 {
        return body;
    }
    let Some(prefix) = body.get(..4) else {
        return body;
    };
    let Ok(len_str) = std::str::from_utf8(prefix) else {
        return body;
    };
    let Ok(pkt_len) = usize::from_str_radix(len_str, 16) else {
        return body;
    };
    if pkt_len >= 4
        && pkt_len + 4 <= body.len()
        && body
            .get(4..pkt_len)
            .is_some_and(|p| p.starts_with(b"# service="))
        && body.get(pkt_len..pkt_len + 4) == Some(b"0000".as_slice())
    {
        return body.get(pkt_len + 4..).unwrap_or_default().to_vec();
    }
    body
}

struct PackReading<'a> {
    node: &'a Compute,
    repo: &'a str,
    ctx: &'a PushContext,
    access: Access,
    snap: Arc<Snapshot>,
    hidden: Option<Hidden>,
    fresh: bool,
}

impl<'a> PackReading<'a> {
    async fn open(
        node: &'a Compute,
        repo: &'a str,
        ctx: &'a PushContext,
        access: Access,
        linearizable: bool,
    ) -> anyhow::Result<Option<PackReading<'a>>> {
        Ok(node
            .repo_for_read(repo, linearizable)
            .await?
            .map(|r| PackReading {
                node,
                repo,
                ctx,
                access,
                snap: r.snapshot(),
                hidden: None,
                fresh: linearizable,
            }))
    }

    async fn catch_up(&mut self) -> anyhow::Result<()> {
        if self.fresh {
            return Ok(());
        }
        if let Some(r) = self.node.repo_for_read(self.repo, true).await? {
            self.snap = r.snapshot();
            self.hidden = None;
        }
        self.fresh = true;
        Ok(())
    }

    async fn hidden(&mut self) -> anyhow::Result<Hidden> {
        if self.hidden.is_none() {
            let hidden = hidden_refs(
                self.node.hooks.visibility.as_deref(),
                self.ctx,
                self.repo,
                self.access,
                &self.snap.meta,
            )
            .await?;
            self.hidden = Some(hidden);
        }
        Ok(self.hidden.clone().unwrap_or_default())
    }

    async fn refs(&mut self, prefixes: &[&str], peel: bool) -> anyhow::Result<RefView<'_>> {
        self.catch_up().await?;
        let hidden = self.hidden().await?;
        let mut view = RefView::new(&self.snap.meta, &hidden, prefixes);
        if peel {
            view.peel(&self.snap).await?;
        }
        Ok(view)
    }

    async fn with_wants(&mut self, wants: &[Oid]) -> anyhow::Result<()> {
        if wants.iter().all(|w| self.snap.lookup(w).is_some()) {
            return Ok(());
        }
        self.catch_up().await
    }

    async fn hide_tags(&mut self, args: &mut FetchArgs) -> anyhow::Result<()> {
        if args.include_tag {
            args.hidden = self.hidden().await?;
        }
        Ok(())
    }
}

fn pack_error(err: &anyhow::Error) -> Status {
    if crate::compute::is_not_found(err) {
        return Status::not_found("repository not found");
    }
    if let Some(refusal) = err.downcast_ref::<protocol::Refusal>() {
        return Status::invalid_argument(refusal.to_string());
    }
    internal(err)
}

#[tonic::async_trait]
impl PackService for Api {
    type UploadPackStream = ResponseStream<PackDataChunk>;

    #[tracing::instrument(name = "enroute::grpc::advertise_refs", skip(self, request))]
    async fn advertise_refs(
        &self,
        request: Request<AdvertiseRefsRequest>,
    ) -> Result<Response<AdvertiseRefsResponse>, Status> {
        let req = request.into_inner();
        let key = parse_repo(req.repo.as_ref())?;
        let caller = parse_caller(req.caller)?;
        let kind = PackServiceKind::try_from(req.service)
            .map_err(|_error| Status::invalid_argument("invalid service kind"))?;

        let payload = match kind {
            PackServiceKind::UploadPack => {
                let v0 = !req.protocol_v2;
                let Some(mut reading) =
                    PackReading::open(&self.compute, key.as_str(), &caller, Access::Read, v0)
                        .await
                        .map_err(|e| pack_error(&e))?
                else {
                    return Err(Status::not_found("repository not found"));
                };
                if v0 {
                    let view = reading.refs(&[], true).await.map_err(|e| pack_error(&e))?;
                    strip_smart_http_prelude(upload_pack_v0::advertisement(&view))
                } else {
                    upload_pack::advertisement(reading.snap.format())
                }
            }
            PackServiceKind::ReceivePack => {
                let raw = match PackReading::open(
                    &self.compute,
                    key.as_str(),
                    &caller,
                    Access::Write,
                    true,
                )
                .await
                .map_err(|e| pack_error(&e))?
                {
                    Some(mut reading) => {
                        let view = reading.refs(&[], false).await.map_err(|e| pack_error(&e))?;
                        receive_pack::advertisement(&view)
                    }
                    None if self.compute.config.create_on_push => {
                        receive_pack::advertisement(&RefView {
                            format: self.compute.config.default_object_format,
                            ..RefView::default()
                        })
                    }
                    None => return Err(Status::not_found("repository not found")),
                };
                strip_smart_http_prelude(raw)
            }
            PackServiceKind::Unspecified => {
                return Err(Status::invalid_argument("service is required"));
            }
        };

        Ok(Response::new(AdvertiseRefsResponse {
            payload: Bytes::from(payload),
        }))
    }

    #[tracing::instrument(name = "enroute::grpc::upload_pack", skip(self, request))]
    async fn upload_pack(
        &self,
        request: Request<UploadPackRequest>,
    ) -> Result<Response<Self::UploadPackStream>, Status> {
        let req = request.into_inner();
        let key = parse_repo(req.repo.as_ref())?;
        let caller = parse_caller(req.caller)?;
        let raw = req.payload;

        let v2 = req
            .protocol_v2
            .then(|| upload_pack::parse_request(&raw))
            .transpose()
            .map_err(|e| pack_error(&e))?;
        let ls_refs = v2.as_ref().is_some_and(|r| r.command == "ls-refs");

        let Some(mut reading) =
            PackReading::open(&self.compute, key.as_str(), &caller, Access::Read, ls_refs)
                .await
                .map_err(|e| pack_error(&e))?
        else {
            return Err(Status::not_found("repository not found"));
        };

        let Some(v2_req) = v2 else {
            let mut parsed =
                upload_pack_v0::parse(reading.snap.format(), &raw).map_err(|e| pack_error(&e))?;
            reading
                .with_wants(&parsed.args.wants)
                .await
                .map_err(|e| pack_error(&e))?;
            if parsed.sends_pack() {
                reading
                    .hide_tags(&mut parsed.args)
                    .await
                    .map_err(|e| pack_error(&e))?;
            }
            let rx = upload_pack_v0::handle(reading.snap, parsed);
            let stream = crate::util::received(rx).map(|item| {
                item.map(|data| PackDataChunk { data })
                    .map_err(|e| pack_error(&e))
            });
            return Ok(Response::new(Box::pin(stream)));
        };

        v2_req
            .check_format(reading.snap.format())
            .map_err(|e| Status::invalid_argument(e.to_string()))?;
        match v2_req.command {
            "ls-refs" => {
                let ask = upload_pack::parse_ls_refs(&v2_req.args).map_err(|e| pack_error(&e))?;
                let view = reading
                    .refs(&ask.prefixes, ask.peel)
                    .await
                    .map_err(|e| pack_error(&e))?;
                let out = upload_pack::ls_refs(&view, ask.symrefs, ask.unborn);
                Ok(Response::new(streamed(vec![PackDataChunk {
                    data: Bytes::from(out),
                }])))
            }
            "fetch" => {
                let mut fetch = upload_pack::parse_fetch(v2_req.format, &v2_req.args)
                    .map_err(|e| pack_error(&e))?;
                reading
                    .with_wants(&fetch.args.wants)
                    .await
                    .map_err(|e| pack_error(&e))?;
                reading
                    .hide_tags(&mut fetch.args)
                    .await
                    .map_err(|e| pack_error(&e))?;
                let rx = upload_pack::fetch(reading.snap, fetch);
                let stream = crate::util::received(rx).map(|item| {
                    item.map(|data| PackDataChunk { data })
                        .map_err(|e| pack_error(&e))
                });
                Ok(Response::new(Box::pin(stream)))
            }
            _ => Ok(Response::new(streamed(Vec::new()))),
        }
    }

    #[tracing::instrument(name = "enroute::grpc::receive_pack", skip(self, request))]
    async fn receive_pack(
        &self,
        request: Request<Streaming<ReceivePackRequest>>,
    ) -> Result<Response<ReceivePackResponse>, Status> {
        let mut incoming = request.into_inner();
        let first = incoming
            .message()
            .await?
            .ok_or_else(|| Status::invalid_argument("missing receive_pack header"))?;
        let Some(receive_pack_request::Part::Header(header)) = first.part else {
            return Err(Status::invalid_argument("first message must be header"));
        };
        let key = parse_repo(header.repo.as_ref())?;
        let caller = parse_caller(header.caller)?;

        let data_stream = incoming.map(|item| match item {
            Ok(msg) => match msg.part {
                Some(receive_pack_request::Part::Data(bytes)) => Ok(bytes),
                Some(receive_pack_request::Part::Header(_)) => {
                    Err(anyhow::anyhow!("unexpected duplicate receive_pack header"))
                }
                None => Ok(Bytes::new()),
            },
            Err(status) => Err(anyhow::anyhow!("receive_pack stream error: {status}")),
        });
        let data_stream =
            Box::pin(data_stream.try_filter(|b| futures::future::ready(!b.is_empty())));

        let payload = self
            .compute
            .push(key.as_str(), data_stream, false, &caller)
            .await
            .map_err(|e| pack_error(&e))?;

        Ok(Response::new(ReceivePackResponse {
            payload: Bytes::from(payload),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::pktline;

    #[test]
    fn strip_prelude_removes_smart_http_service_header() {
        let mut raw = Vec::new();
        pktline::line(&mut raw, "# service=git-upload-pack\n");
        pktline::flush(&mut raw);
        pktline::line(&mut raw, "0000000000000000000000000000000000000000 HEAD\n");
        pktline::flush(&mut raw);

        let stripped = strip_smart_http_prelude(raw);
        assert!(stripped.starts_with(b"00320000000000000000000000000000000000000000 HEAD\n"));
    }

    #[test]
    fn strip_prelude_leaves_v2_advertisement_unchanged() {
        let mut raw = Vec::new();
        pktline::line(&mut raw, "version 2\n");
        pktline::flush(&mut raw);

        assert_eq!(strip_smart_http_prelude(raw.clone()), raw);
    }
}
