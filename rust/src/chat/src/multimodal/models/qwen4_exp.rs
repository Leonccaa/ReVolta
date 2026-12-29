// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Qwen4 and Flash-Next video sampling, temporal padding and encoder metadata.

use llm_multimodal::{
    FrameSampling, PreProcessorConfig, VideoClip, VideoFetchConfig, media::sampled_frame_indices,
};

use super::super::registry::VideoPolicy;

pub(super) fn video_policy(config: &PreProcessorConfig) -> VideoPolicy {
    let max_frames = config.get_extra::<usize>("num_frames").filter(|n| *n > 0);
    VideoPolicy {
        sampling: max_frames.map(|max_frames| FrameSampling::UpTo { max_frames }),
        resample: max_frames.map(|_| resample as fn(&mut VideoClip, &PreProcessorConfig)),
        write_sampling: Some(write_sampling),
        // The checkpoint computes its resize grid from complete temporal
        // groups, including when the loader uses the upstream frame count.
        pad_before_resize: true,
    }
}

/// The Python loader lets the processor resample only when it read every
/// frame. Preserve source indices for the timestamp tokens.
fn resample(clip: &mut VideoClip, _: &PreProcessorConfig) {
    let Some(sampling) = &mut clip.sampling else {
        return;
    };
    let count = sampling.frame_indices.len();
    if clip.source_frame_count != Some(count) {
        return;
    }
    let indices = sampled_frame_indices(
        count,
        sampling.source_fps,
        VideoFetchConfig {
            sampling: FrameSampling::EvenRounded,
            ..Default::default()
        },
    );
    if indices.len() == count {
        return;
    }
    let keep = |i: &mut usize| {
        let selected = indices.binary_search(i).is_ok();
        *i += 1;
        selected
    };
    let mut index = 0;
    if let Some(rgb) = &mut clip.rgb_video {
        rgb.frames.retain(|_| keep(&mut index));
    } else {
        clip.frames.retain(|_| keep(&mut index));
    }
    sampling.frame_indices = indices;
}

fn write_sampling(times: Vec<f64>, data: &mut super::super::MmKwargsItem) {
    use vllm_engine_core_client::protocol::dtype::TensorDtype;
    use vllm_engine_core_client::protocol::tensor::WireTensor;
    let n = times.len();
    let bytes = times.into_iter().flat_map(f64::to_ne_bytes).collect();
    data.insert(
        "timestamps".to_owned(),
        super::super::metadata::batched(WireTensor::from_raw(TensorDtype::F64, vec![n], bytes)),
    );
}

/// Qwen-VL EPD carries one patch grid and, for a video, the actual
/// timestamps of the merged groups. No frame sampling is needed here.
pub(super) fn prepare_reference(
    context: &super::super::MultimodalModelContext,
    support: &super::super::VisionModalitySupport,
    reference: &super::super::metadata::Reference<'_>,
    remaining: usize,
) -> crate::error::Result<(
    llm_multimodal::PromptReplacement,
    super::super::PreparedItem,
)> {
    use llm_multimodal::{Modality, PromptReplacement, TokenId};
    use serde::Deserialize;
    use vllm_engine_core_client::protocol::multimodal::MmKwargsItem;
    use vllm_engine_core_client::protocol::tensor::WireTensor;

    use super::super::metadata::batched;
    use super::super::registry::ModelMetadataExt;
    use super::super::{MmModality, PreparedItem};
    use crate::error::{
        Error, bail_invalid_preprocessed_multimodal, invalid_preprocessed_multimodal,
    };

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Image {
        image_grid_thw: [usize; 3],
    }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Video {
        video_grid_thw: [usize; 3],
        timestamps: Vec<f64>,
    }

    let invalid = |e| invalid_preprocessed_multimodal!("invalid encoder metadata: {e}");
    let (grid, key, timestamps) = if reference.modality == MmModality::Image {
        let image = Image::deserialize(reference.payload).map_err(invalid)?;
        (image.image_grid_thw, "image_grid_thw", None)
    } else {
        let video = Video::deserialize(reference.payload).map_err(invalid)?;
        (
            video.video_grid_thw,
            "video_grid_thw",
            Some(video.timestamps),
        )
    };
    let [t, h, w] = grid;
    let metadata = context.metadata();
    let merge = metadata.config_u32(&["vision_config", "spatial_merge_size"]).unwrap_or(2) as usize;
    if merge == 0
        || grid.contains(&0)
        || h % merge != 0
        || w % merge != 0
        || timestamps.as_ref().map_or(1, Vec::len) != t
    {
        bail_invalid_preprocessed_multimodal!("invalid grid or timestamp count for {key}");
    }
    let count = (h / merge)
        .checked_mul(w / merge)
        .and_then(|n| n.checked_mul(t))
        .filter(|n| *n <= remaining)
        .ok_or_else(|| invalid_preprocessed_multimodal!("encoder grid exceeds max_model_len"))?;
    let mut data = MmKwargsItem::new();
    data.insert(
        key.to_owned(),
        batched(
            WireTensor::from_i64(vec![3], grid.map(|n| n as i64).to_vec())
                .map_err(Error::Multimodal)?,
        ),
    );
    let placeholder = &support.placeholder;
    let pad = placeholder.embed_token_id as TokenId;
    let replacement = if let Some(times) = timestamps {
        let Some([start, _, end]) = placeholder.wrapped_marker_token_ids.as_deref() else {
            bail_invalid_preprocessed_multimodal!("video metadata requires vision markers");
        };
        let mut tokens = Vec::with_capacity(count);
        for seconds in &times {
            if *seconds < 0.0 {
                bail_invalid_preprocessed_multimodal!("invalid video timestamp");
            }
            tokens.extend(metadata.encode_plain("qwen3_vl", &format!("<{seconds:.1} seconds>"))?);
            tokens.push(*start as TokenId);
            tokens.extend(std::iter::repeat_n(pad, count / t));
            tokens.push(*end as TokenId);
            if tokens.len() > remaining {
                bail_invalid_preprocessed_multimodal!("video placeholders exceed max_model_len");
            }
        }
        write_sampling(times, &mut data);
        PromptReplacement::sequence(Modality::Video, &placeholder.token, tokens)
    } else {
        PromptReplacement::sequence(Modality::Image, &placeholder.token, vec![pad; count])
    };
    Ok((
        replacement,
        PreparedItem {
            data,
            mm_hash: reference.key.to_owned(),
        },
    ))
}

#[cfg(test)]
mod tests {
    use image::DynamicImage;
    use llm_multimodal::{VideoSamplingInfo, VideoSource};

    use super::*;

    #[test]
    fn temporal_padding_is_independent_of_loader_frame_count() {
        let defaults = video_policy(&PreProcessorConfig::default());
        assert!(
            defaults.pad_before_resize
                && defaults.sampling.is_none()
                && defaults.resample.is_none()
        );
        let configured = video_policy(&serde_json::from_str(r#"{"num_frames":8}"#).unwrap());
        assert!(configured.pad_before_resize && configured.resample.is_some());
        assert_eq!(
            configured.sampling,
            Some(FrameSampling::UpTo { max_frames: 8 })
        );
    }

    #[test]
    fn only_resample_when_the_loader_read_every_frame() {
        for (fps, total, picked, expected) in [
            (8., 5, vec![0, 1, 2, 3, 4], vec![0, 1, 3, 4]),
            (8., 6, vec![0, 1, 2, 3, 4], vec![0, 1, 2, 3, 4]),
            (1., 5, vec![0, 1, 2, 3, 4], vec![0, 1, 2, 3, 4]),
            (8., 9, vec![0, 2, 4, 6, 8], vec![0, 2, 4, 6, 8]),
        ] {
            let mut clip = VideoClip::new(
                picked.iter().map(|&i| DynamicImage::new_rgb8(i as u32 + 1, 1)).collect(),
                Default::default(),
                VideoSource::InlineBytes,
                String::new(),
            )
            .with_sampling(Some(VideoSamplingInfo {
                source_fps: fps,
                frame_indices: picked,
            }));
            clip.source_frame_count = Some(total);
            resample(&mut clip, &PreProcessorConfig::default());
            assert_eq!(clip.sampling.unwrap().frame_indices, expected);
            assert_eq!(
                clip.frames.iter().map(|f| f.width() as usize - 1).collect::<Vec<_>>(),
                expected
            );
        }
    }
}
