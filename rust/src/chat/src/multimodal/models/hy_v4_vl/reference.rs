// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Rebuild the same prompt as local preprocessing from encoder-supplied grids.

use llm_multimodal::{Modality, PromptReplacement};
use serde::Deserialize;
use vllm_engine_core_client::protocol::multimodal::MmKwargsItem;
use vllm_engine_core_client::protocol::tensor::WireTensor;

use super::{Hy4VLSpec, HyV4VisionParams, processor, sampling};
use crate::error::{
    Error, Result, bail_invalid_preprocessed_multimodal, invalid_preprocessed_multimodal,
};
use crate::multimodal::metadata::{Reference, batched};
use crate::multimodal::{MmModality, MultimodalModelContext, PreparedItem, VisionModalitySupport};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Image {
    image_grid_thw: [u32; 3],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Video {
    video_grid_thw: [u32; 3],
    video_timestamps: Vec<f64>,
}

pub(in crate::multimodal) fn prepare_reference(
    context: &MultimodalModelContext,
    support: &VisionModalitySupport,
    reference: &Reference<'_>,
    remaining: usize,
) -> Result<(PromptReplacement, PreparedItem)> {
    let invalid = |e| invalid_preprocessed_multimodal!("invalid encoder metadata: {e}");
    let (grid, key, times, modality, defaults) = if reference.modality == MmModality::Image {
        let image = Image::deserialize(reference.payload).map_err(invalid)?;
        if image.image_grid_thw[0] != 1 {
            bail_invalid_preprocessed_multimodal!("image grid must contain one frame");
        }
        (
            image.image_grid_thw,
            "image_grid_thw",
            None,
            Modality::Image,
            HyV4VisionParams::image(),
        )
    } else {
        let video = Video::deserialize(reference.payload).map_err(invalid)?;
        (
            video.video_grid_thw,
            "video_grid_thw",
            Some(video.video_timestamps),
            Modality::Video,
            HyV4VisionParams::video(),
        )
    };
    let metadata = context.metadata();
    let params = Hy4VLSpec.vision_params(metadata.config, &support.config, modality, defaults)?;
    let [t, h, w] = grid.map(|n| n as usize);
    let count = processor::vision_token_count(&params, t, h, w, times.is_some())
        .map_err(|e| invalid_preprocessed_multimodal!("invalid encoder grid: {e}"))?;
    if count > remaining {
        bail_invalid_preprocessed_multimodal!("encoder grid exceeds max_model_len");
    }
    let mut data = MmKwargsItem::new();
    data.insert(
        key.into(),
        batched(
            WireTensor::from_i64(vec![3], grid.map(i64::from).to_vec())
                .map_err(Error::Multimodal)?,
        ),
    );
    let tokens = Hy4VLSpec::structural_tokens(&metadata)?;
    let placeholder = &support.placeholder.token;
    let replacement = if let Some(times) = times {
        let frames = t.div_ceil(params.temporal_patch_size);
        if times.len() != frames || times.iter().any(|&time| time < 0.0 || !time.is_finite()) {
            bail_invalid_preprocessed_multimodal!("invalid video timestamps for encoder grid");
        }
        let replacement = tokens.video_replacement(
            &metadata,
            placeholder,
            count / frames,
            times.iter().copied(),
        )?;
        data.insert("video_timestamps".into(), sampling::timestamps(times));
        replacement
    } else {
        tokens.image_replacement(placeholder, count)
    };
    Ok((
        replacement,
        PreparedItem {
            data,
            mm_hash: reference.key.to_owned(),
        },
    ))
}
