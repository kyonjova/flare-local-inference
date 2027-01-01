/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! In-place development patching of named `PreparedWeightCatalog` views (such as
//! steering and guardrail sidecar tensors) without recompiling graphs or touching
//! unchanged weight blobs.

use super::*;
use ring::{
    digest::{Context as Sha256Context, SHA256},
    rand::SecureRandom,
    signature::KeyPair,
};

pub struct PatchViewsRequest<'a> {
    pub source: &'a Path,
    pub output: &'a Path,
    pub publishers: &'a [crate::runtime_core::Publisher],
    pub key: &'a ring::signature::Ed25519KeyPair,
    pub views: &'a BTreeMap<String, Vec<u8>>,
    pub served_model_name: Option<&'a str>,
}

fn remap_id(id: &mut Vec<u8>, remap: &BTreeMap<Vec<u8>, Vec<u8>>) {
    if let Some(new_id) = remap.get(id) {
        *id = new_id.clone();
    }
}

fn remap_payload_use(use_: &mut Option<wire::PayloadUse>, remap: &BTreeMap<Vec<u8>, Vec<u8>>) {
    if let Some(u) = use_.as_mut()
        && let Some(slice) = u.slice.as_mut()
    {
        remap_id(&mut slice.payload_id, remap);
    }
}

/// Reject partially overlapping patch ranges targeting the same payload.
fn validate_non_overlapping_patches(patches: &[(u64, &[u8])]) -> Result<()> {
    let mut prev_end: u64 = 0;
    for &(off, bytes) in patches {
        if off < prev_end {
            return Err(invalid(format!(
                "overlapping patch range at payload offset {off} (previous patch ended at {prev_end})"
            )));
        }
        prev_end = off
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| invalid("patch range end overflow"))?;
    }
    Ok(())
}

/// Overlay any patches intersecting `[chunk_off .. chunk_off + buf.len()]` into `buf`.
fn apply_chunk_patches(chunk_off: u64, buf: &mut [u8], patches: &[(u64, &[u8])]) {
    let chunk_end = chunk_off + buf.len() as u64;
    for &(p_off, p_bytes) in patches {
        let p_end = p_off + p_bytes.len() as u64;
        if p_end <= chunk_off || p_off >= chunk_end {
            continue;
        }
        let lo = chunk_off.max(p_off);
        let hi = chunk_end.min(p_end);
        let dst_start = (lo - chunk_off) as usize;
        let src_start = (lo - p_off) as usize;
        let len = (hi - lo) as usize;
        buf[dst_start..dst_start + len].copy_from_slice(&p_bytes[src_start..src_start + len]);
    }
}

/// Patch named `PreparedWeightCatalog` views across all deployments and ranks,
/// hardlinking untouched companion files and re-signing as a local development core.
pub fn patch_views(request: &PatchViewsRequest<'_>) -> Result<()> {
    if request.views.is_empty() {
        return Err(invalid("patch_views requires at least one view replacement"));
    }
    if request.output.exists() {
        return Err(invalid(format!(
            "destination exists: {}",
            request.output.display()
        )));
    }
    if let Some(name) = request.served_model_name
        && (name.trim().is_empty() || name.len() > 256 || name.chars().any(char::is_control))
    {
        return Err(invalid(
            "served model name must contain 1..256 bytes without control characters",
        ));
    }

    let verified = Verified::open(request.source, None)?;
    let metadata = &verified.metadata;
    let envelope = protection::envelope(&metadata.envelope)?;
    let mut core = wire::CoreBody::decode(envelope.core_body.as_slice())
        .map_err(|e| invalid(format!("invalid core body: {e}")))?;

    let mut deployments: Vec<(u32, wire::DeploymentBody)> = Vec::new();
    for signed in &envelope.deployments {
        let authenticated = protection::verify_metadata(
            metadata,
            request.publishers,
            protection::Selection::Deployment {
                deployment: signed.index as usize,
                rank: None,
            },
        )?;
        let mut body = authenticated
            .deployment()
            .cloned()
            .ok_or_else(|| invalid("core has no prepared deployment"))?;
        if let Some(name) = request.served_model_name {
            body.contract
                .as_mut()
                .ok_or_else(|| invalid("deployment has no serving contract"))?
                .served_names = vec![name.to_owned()];
        }
        deployments.push((signed.index, body));
    }

    let mut ranks: Vec<(u32, u32, wire::RankBody)> = Vec::new();
    for signed in &envelope.ranks {
        let authenticated = protection::verify_metadata(
            metadata,
            request.publishers,
            protection::Selection::Deployment {
                deployment: signed.deployment as usize,
                rank: Some(signed.rank),
            },
        )?;
        let body = authenticated
            .rank(signed.rank)
            .cloned()
            .ok_or_else(|| invalid("core has no prepared rank body"))?;
        ranks.push((signed.deployment, signed.rank, body));
    }

    let _payloads = verified.payload_files()?;
    let mut locations = metadata.locations.clone();
    let root = metadata.path.parent().unwrap_or(Path::new("."));

    // Map old payload_id -> (offset -> replacement bytes) across all matching views.
    let mut matched_views: BTreeSet<String> = BTreeSet::new();
    let mut payload_patches: BTreeMap<Vec<u8>, BTreeMap<u64, &[u8]>> = BTreeMap::new();

    for (_dep_idx, _rank_id, rank_body) in &ranks {
        let Some(catalog) = crate::core::prepared_weights::catalog(rank_body)? else {
            continue;
        };
        for view in &catalog.views {
            let Some(new_bytes) = request.views.get(&view.name) else {
                continue;
            };
            if new_bytes.len() as u64 != view.nbytes {
                return Err(invalid(format!(
                    "view {:?} expects {} bytes (shape {:?}, dtype {}), got {} bytes",
                    view.name,
                    view.nbytes,
                    view.shape,
                    view.dtype,
                    new_bytes.len()
                )));
            }
            let alloc = rank_body
                .allocations
                .get(view.allocation as usize)
                .ok_or_else(|| {
                    invalid(format!(
                        "view {:?} references out-of-range allocation {}",
                        view.name, view.allocation
                    ))
                })?;
            let view_end = view
                .offset
                .checked_add(view.nbytes)
                .ok_or_else(|| invalid("view byte range overflow"))?;

            let mut found_init = false;
            for init in &rank_body.initializers {
                if init.allocation != alloc.name {
                    continue;
                }
                let Some(slice) = init.source.as_ref().and_then(|u| u.slice.as_ref()) else {
                    continue;
                };
                let init_end = init
                    .destination_offset
                    .checked_add(slice.nbytes)
                    .ok_or_else(|| invalid("initializer byte range overflow"))?;
                if view.offset >= init.destination_offset && view_end <= init_end {
                    let rel = view.offset - init.destination_offset;
                    let payload_off = slice
                        .offset
                        .checked_add(rel)
                        .ok_or_else(|| invalid("payload patch offset overflow"))?;
                    let entry = payload_patches.entry(slice.payload_id.clone()).or_default();
                    if let Some(existing) = entry.insert(payload_off, new_bytes.as_slice())
                        && existing != new_bytes.as_slice()
                    {
                        return Err(invalid(format!(
                            "conflicting patch bytes for view {:?} at payload offset {payload_off}",
                            view.name
                        )));
                    }
                    found_init = true;
                    break;
                }
            }
            if !found_init {
                return Err(invalid(format!(
                    "view {:?} in allocation {:?} is not backed by a contiguous initializer",
                    view.name, alloc.name
                )));
            }
            matched_views.insert(view.name.clone());
        }
    }

    let missing: Vec<&String> = request
        .views
        .keys()
        .filter(|name| !matched_views.contains(*name))
        .collect();
    if !missing.is_empty() {
        return Err(invalid(format!(
            "requested views not found in prepared weight catalog: {missing:?}"
        )));
    }

    for spans in payload_patches.values() {
        let ordered: Vec<(u64, &[u8])> = spans.iter().map(|(&off, &bytes)| (off, bytes)).collect();
        validate_non_overlapping_patches(&ordered)?;
    }

    // Group patched payload_ids by companion file so each modified file is written once.
    let mut file_to_targets: BTreeMap<String, Vec<(Vec<u8>, String)>> = BTreeMap::new();
    for old_id in payload_patches.keys() {
        let locs: Vec<&wire::PayloadLocation> = locations
            .locations
            .iter()
            .filter(|l| l.payload_id == *old_id)
            .collect();
        if locs.is_empty() {
            return Err(invalid("patched payload has no location entry"));
        }
        for loc in locs {
            if loc.file.is_empty() {
                return Err(invalid(
                    "patching tensors embedded in primary model.safetensors is unsupported",
                ));
            }
            file_to_targets
                .entry(loc.file.clone())
                .or_default()
                .push((old_id.clone(), loc.tensor.clone()));
        }
    }

    let staging = unique_staging(request.output, "patch")?;
    fs::create_dir(&staging).map_err(|e| invalid(format!("create patch staging: {e}")))?;
    let _guard = TempDirectory(staging.clone());

    // Write all patched companion files in parallel (streaming with <1 MiB RAM per thread!).
    let work_items: Vec<(&String, &Vec<(Vec<u8>, String)>)> = file_to_targets.iter().collect();
    let patch_results: Vec<Result<Vec<(Vec<u8>, Vec<u8>)>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = work_items
            .iter()
            .map(|(relative, targets)| {
                let patches_ref = &payload_patches;
                let staging_ref = &staging;
                scope.spawn(move || -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
                    let src_path = root.join(relative);
                    let dst_path = staging_ref.join(relative);
                    if let Some(parent) = dst_path.parent() {
                        fs::create_dir_all(parent)
                            .map_err(|e| invalid(format!("create patched payload dir: {e}")))?;
                    }
                    let cont = container::Container::open(&src_path)?;
                    let target_by_tensor: BTreeMap<&str, &Vec<u8>> = targets
                        .iter()
                        .map(|(oid, tname)| (tname.as_str(), oid))
                        .collect();

                    let out_file = OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(&dst_path)
                        .map_err(|e| invalid(format!("create patched companion {relative}: {e}")))?;
                    let mut writer = Writer::new(out_file, cont.format())?;
                    let mut digest_cells: Vec<(Vec<u8>, Arc<std::sync::Mutex<Sha256Context>>)> =
                        Vec::new();

                    for tname in cont.tensor_names() {
                        if tname.starts_with(container::ALIGNMENT_PREFIX) {
                            continue;
                        }
                        let slice = cont.tensor(tname)?;
                        if let Some(&old_id) = target_by_tensor.get(tname) {
                            let patches: Vec<(u64, &[u8])> = patches_ref
                                .get(old_id)
                                .expect("patch map present")
                                .iter()
                                .map(|(&off, &bytes)| (off, bytes))
                                .collect();
                            let ctx = Arc::new(std::sync::Mutex::new(Sha256Context::new(&SHA256)));
                            digest_cells.push((old_id.clone(), Arc::clone(&ctx)));
                            let slice_len = slice.len();
                            writer.add(
                                tname,
                                slice_len,
                                Source::Reader(Box::new(move |offset, buf| {
                                    slice.read_at(offset, buf)?;
                                    apply_chunk_patches(offset, buf, &patches);
                                    ctx.lock().expect("sha256 mutex").update(buf);
                                    Ok(())
                                })),
                            )?;
                        } else {
                            writer.add(tname, slice.len(), Source::Slice(slice))?;
                        }
                    }
                    writer.finish()?;

                    let mut remaps = Vec::with_capacity(digest_cells.len());
                    for (old_id, ctx_arc) in digest_cells {
                        let ctx = Arc::try_unwrap(ctx_arc)
                            .map_err(|_| invalid("sha256 context still referenced"))?
                            .into_inner()
                            .expect("sha256 mutex");
                        let new_id = ctx.finish().as_ref().to_vec();
                        remaps.push((old_id, new_id));
                    }
                    Ok(remaps)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| invalid("companion patch worker panicked"))?
            })
            .collect()
    });

    let mut id_remap: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
    for res in patch_results {
        for (old_id, new_id) in res? {
            if let Some(prev) = id_remap.insert(old_id, new_id.clone())
                && prev != new_id
            {
                return Err(invalid(
                    "replicated payload produced inconsistent digests across companions",
                ));
            }
        }
    }

    // Hardlink every untouched companion file (zero bytes copied!).
    let untouched_files: BTreeSet<&String> = locations
        .locations
        .iter()
        .filter(|l| !l.file.is_empty() && !file_to_targets.contains_key(&l.file))
        .map(|l| &l.file)
        .collect();
    for relative in untouched_files {
        let destination = staging.join(relative);
        if let Some(parent) = destination.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| invalid(format!("create payload directory: {e}")))?;
        }
        if fs::hard_link(root.join(relative), &destination).is_err() {
            crate::core::cache::copy_file(&root.join(relative), &destination)
                .map_err(|e| invalid(format!("copy payload companion: {e}")))?;
        }
    }

    // Rewrite payload IDs in every RankBody, DeploymentBody, CoreBody, and LocationSet.
    for p in &mut core.payloads {
        remap_id(&mut p.id, &id_remap);
    }
    for loc in &mut locations.locations {
        remap_id(&mut loc.payload_id, &id_remap);
    }

    let mut encoded_ranks: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(ranks.len());
    let mut rank_digests: BTreeMap<(u32, u32), Vec<u8>> = BTreeMap::new();
    for (dep_idx, rank_id, mut rank_body) in ranks {
        for p in &mut rank_body.payloads {
            remap_id(&mut p.id, &id_remap);
        }
        for init in &mut rank_body.initializers {
            remap_payload_use(&mut init.source, &id_remap);
        }
        for si in &mut rank_body.strided_initializers {
            remap_payload_use(&mut si.source, &id_remap);
        }
        for ext in &mut rank_body.external_extents {
            for seg in &mut ext.segments {
                if let Some(slice) = seg.slice.as_mut() {
                    remap_id(&mut slice.payload_id, &id_remap);
                }
            }
            remap_payload_use(&mut ext.directory, &id_remap);
        }
        let bytes = rank_body.encode_to_vec();
        rank_digests.insert((dep_idx, rank_id), protection::sha256(&bytes).to_vec());
        encoded_ranks.push((dep_idx, rank_id, bytes));
    }

    let mut encoded_deployments: Vec<(u32, Vec<u8>)> = Vec::with_capacity(deployments.len());
    for (dep_idx, mut dep_body) in deployments {
        for p in &mut dep_body.payloads {
            remap_id(&mut p.id, &id_remap);
        }
        for rc in &mut dep_body.ranks {
            if let Some(digest) = rank_digests.get(&(dep_idx, rc.rank)) {
                rc.body_digest = digest.clone();
            }
        }
        let bytes = dep_body.encode_to_vec();
        if let Some(dc) = core.deployments.get_mut(dep_idx as usize) {
            dc.body_digest = protection::sha256(&bytes).to_vec();
        }
        encoded_deployments.push((dep_idx, bytes));
    }

    let mut core_id = [0u8; 32];
    ring::rand::SystemRandom::new()
        .fill(&mut core_id)
        .map_err(|_| invalid("generate core identity"))?;
    let public_key: [u8; 32] = request
        .key
        .public_key()
        .as_ref()
        .try_into()
        .map_err(|_| invalid("invalid signing key"))?;
    core.core_id = core_id.to_vec();
    let publisher = core
        .publisher
        .as_mut()
        .ok_or_else(|| invalid("core has no publisher"))?;
    publisher.namespace = "local-development".into();
    publisher.official_source = "local-development".into();
    publisher.development = true;

    let mut builder =
        protection::EnvelopeBuilder::new(core.encode_to_vec(), public_key, core_id)?;
    for (dep_idx, body) in encoded_deployments {
        builder.deployment(dep_idx, body)?;
    }
    for (dep_idx, rank_id, body) in encoded_ranks {
        builder.rank(dep_idx, rank_id, body)?;
    }
    let signed = builder.sign_envelope(request.key)?;
    schema::validate_locations(&locations)?;

    let primary = staging.join("model.safetensors");
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&primary)
        .map_err(|e| invalid(format!("create patched primary: {e}")))?;
    let mut writer = Writer::new(file, metadata.primary().format())?;
    for name in metadata.primary().tensor_names() {
        if name.starts_with(container::ALIGNMENT_PREFIX)
            || name.starts_with(reader::EXTERNAL_BODY_PREFIX)
            || name == reader::MANIFEST
            || name == reader::LOCATIONS
        {
            continue;
        }
        let slice = metadata.primary().tensor(name)?;
        writer.add(name, slice.len(), Source::Slice(slice))?;
    }
    writer.add(
        reader::MANIFEST,
        signed.manifest.len() as u64,
        Source::Bytes(signed.manifest),
    )?;
    for (sha256, bytes) in signed.external_bodies {
        let name = reader::external_body_tensor(&sha256);
        writer.add(&name, bytes.len() as u64, Source::Bytes(bytes))?;
    }
    let encoded_locations = locations.encode_to_vec();
    writer.add(
        reader::LOCATIONS,
        encoded_locations.len() as u64,
        Source::Bytes(encoded_locations),
    )?;
    writer.finish()?;

    drop(Verified::open(&staging, None)?);
    crate::core::cache::synchronize(&staging)?;
    crate::core::cache::rename_noreplace(&staging, request.output)
        .map_err(|e| invalid(format!("publish patched core: {e}")))?;
    sync_parent(request.output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apply_chunk_patches_overlays_across_chunk_boundaries() {
        let p0 = [10u8, 11, 12, 13];
        let p1 = [20u8, 21];
        let patches: Vec<(u64, &[u8])> = vec![(2, &p0), (7, &p1)];
        validate_non_overlapping_patches(&patches).unwrap();

        let mut c0 = [0u8; 4];
        apply_chunk_patches(0, &mut c0, &patches);
        assert_eq!(c0, [0, 0, 10, 11]);

        let mut c1 = [0u8; 5];
        apply_chunk_patches(4, &mut c1, &patches);
        assert_eq!(c1, [12, 13, 0, 20, 21]);
    }

    #[test]
    fn validate_non_overlapping_patches_rejects_partial_overlap() {
        let p0 = [1u8; 8];
        let p1 = [2u8; 4];
        assert!(validate_non_overlapping_patches(&[(0, &p0), (8, &p1)]).is_ok());
        assert!(validate_non_overlapping_patches(&[(0, &p0), (4, &p1)]).is_err());
    }
}
