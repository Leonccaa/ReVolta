// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! HY4-VL video frame sampling: the reference `sample_frames` index rule.
//!
//! Port of `HYV4VLVideoProcessor.sample_frames` in
//! `transformers_utils/processors/hy_v4.py` (the `fps` branch; the mutually
//! exclusive `num_frames` branch is not ported — serving samples by rate).

use super::{Hy4VLSpec, round_half_to_even};
use crate::multimodal::registry::VideoPolicy;
use llm_multimodal::{FrameSampling, PreProcessorConfig, VideoClip, VideoSamplingInfo};
use vllm_engine_core_client::protocol::dtype::TensorDtype;
use vllm_engine_core_client::protocol::multimodal::{
    MmField, MmFieldElem, MmFlatField, MmKwargValue, MmKwargsItem, MmSlice, SliceSpec,
};
use vllm_engine_core_client::protocol::tensor::WireTensor;

pub(in crate::multimodal) fn video_policy(config: &PreProcessorConfig) -> VideoPolicy {
    let Some(max_frames) = config.get_extra::<usize>("num_frames").filter(|&n| n > 0) else {
        return VideoPolicy::default();
    };
    VideoPolicy {
        sampling: Some(FrameSampling::UpTo { max_frames }),
        resample: Some(resample),
        write_sampling: Some(write_sampling),
        pad_before_resize: false,
    }
}

// The loader already sampled long clips. Only a complete clip goes through
// the processor's second selection. Segment midpoints can repeat even when
// the selected count equals the input length.
fn resample(clip: &mut VideoClip, config: &PreProcessorConfig) {
    let Some(sampling) = &mut clip.sampling else {
        return;
    };
    if !crate::multimodal::video::loaded_all_frames(sampling, clip.source_frame_count) {
        return;
    }
    let count = sampling.frame_indices.len();
    let Some(picks) = sample_frame_indices(
        count,
        sampling.source_fps,
        config.get_extra("fps").unwrap_or(super::processor::DEFAULT_SAMPLING_FPS),
        config.get_extra("min_frames").unwrap_or(4),
        config.get_extra("max_frames").unwrap_or(100),
    ) else {
        return;
    };
    if let Some(rgb) = &mut clip.rgb_video {
        rgb.frames = picks.iter().map(|&i| rgb.frames[i].clone()).collect();
    } else {
        clip.frames = picks.iter().map(|&i| clip.frames[i].clone()).collect();
    }
    sampling.frame_indices = picks;
}

fn write_sampling(
    sampling: &VideoSamplingInfo,
    config: &PreProcessorConfig,
    data: &mut MmKwargsItem,
) {
    // Keep the same source times as the prompt, without the pixel dtype cast.
    if let Some(times) =
        Hy4VLSpec::sampled_frame_seconds(sampling, config.temporal_patch_size.unwrap_or(1))
    {
        data.insert("video_timestamps".into(), timestamps(times));
    }
}

pub(super) fn timestamps(times: Vec<f64>) -> MmFieldElem {
    let n = times.len();
    let bytes = times.into_iter().flat_map(f64::to_ne_bytes).collect();
    MmFieldElem {
        data: Some(MmKwargValue::Tensor(WireTensor::from_raw(
            TensorDtype::F64,
            vec![n],
            bytes,
        ))),
        field: MmField::Flat(MmFlatField {
            slices: vec![MmSlice::Slice(SliceSpec {
                start: Some(0),
                stop: Some(n as isize),
                step: None,
            })],
            dim: 0,
            keep_on_cpu: true,
        }),
    }
}

/// The picked source-frame indices of the reference `sample_frames`:
/// `count = min(total, max(min_frames, min(max_frames, floor(total /
/// container_fps * sample_fps))))` frames — a non-positive `sample_fps`
/// takes the reference's `else maximum` branch — then each segment's
/// midpoint `min((round(segment * i) + round(segment * (i + 1))) // 2,
/// total - 1)` with `segment = (total - 1) / count`, where `round` is
/// Python's round-half-to-even (`np.round`) and `//` integer floor
/// division. Assumes `min_frames >= 1` like the reference's
/// `kwargs.get("min_frames") or self.min_frames` defaulting.
///
/// Returns `None` where the reference raises `ValueError`: no frames in the
/// container or a non-positive/non-finite container fps.
pub(super) fn sample_frame_indices(
    total_frames: usize,
    container_fps: f64,
    sample_fps: f64,
    min_frames: usize,
    max_frames: usize,
) -> Option<Vec<usize>> {
    if total_frames == 0 || !(container_fps.is_finite() && container_fps > 0.0) {
        return None;
    }
    let desired = if sample_fps > 0.0 {
        (total_frames as f64 / container_fps * sample_fps).floor() as usize
    } else {
        max_frames
    };
    let count = total_frames.min(min_frames.max(max_frames.min(desired)));
    let segment = (total_frames - 1) as f64 / count as f64;
    Some(
        (0..count)
            .map(|i| {
                let lo = round_half_to_even(segment * i as f64) as usize;
                let hi = round_half_to_even(segment * (i + 1) as f64) as usize;
                ((lo + hi) / 2).min(total_frames - 1)
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn midpoint_selection_applies_only_to_complete_clips() {
        use image::{DynamicImage, Rgb, RgbImage};
        use llm_multimodal::VideoSource;
        use serde_json::json;

        let config =
            PreProcessorConfig::from_value(json!({"num_frames": 16, "min_frames": 2})).unwrap();
        let policy = video_policy(&config);
        assert!(matches!(
            policy.sampling,
            Some(FrameSampling::UpTo { max_frames: 16 })
        ));
        let mut clip = VideoClip::new_with_sample_fps(
            (0..8)
                .map(|i| DynamicImage::ImageRgb8(RgbImage::from_pixel(1, 1, Rgb([i, 0, 0]))))
                .collect(),
            bytes::Bytes::new(),
            VideoSource::InlineBytes,
            "test".into(),
            8.0,
        );
        clip.sampling = Some(VideoSamplingInfo {
            source_fps: 8.0,
            frame_indices: (0..8).collect(),
        });
        let select = policy.resample.unwrap();
        // An edit list can hide the last sample despite contiguous indices.
        clip.source_frame_count = Some(9);
        select(&mut clip, &config);
        assert_eq!(clip.frames.len(), 8);
        clip.source_frame_count = Some(8);
        select(&mut clip, &config);
        assert_eq!(clip.sampling.as_ref().unwrap().frame_indices, [2, 5]);
        assert_eq!(
            clip.frames.iter().map(|f| f.as_rgb8().unwrap().as_raw()[0]).collect::<Vec<_>>(),
            [2, 5]
        );
        clip.sampling.as_mut().unwrap().frame_indices = vec![0, 31];
        select(&mut clip, &config);
        assert_eq!(clip.sampling.unwrap().frame_indices, [0, 31]);
    }

    /// Every expected index list in this module was produced by running the
    /// reference `sample_frames` formula (`np.round` included) verbatim.
    #[test]
    fn picks_segment_midpoints_at_the_reference_rate() {
        // 240 frames at 24 fps sampled at 2 fps: floor(240/24*2) = 20
        // picks, segment 239/20 = 11.95, midpoints 6, 18, 30, ...
        assert_eq!(
            sample_frame_indices(240, 24.0, 2.0, 4, 100).unwrap(),
            vec![
                6, 18, 30, 42, 54, 66, 78, 90, 102, 114, 125, 137, 149, 161, 173, 185, 197, 209,
                221, 233
            ]
        );
        // A non-integer desired count floors: floor(240/24*1.5) = 15.
        assert_eq!(
            sample_frame_indices(240, 24.0, 1.5, 4, 100).unwrap(),
            vec![
                8, 24, 40, 56, 72, 88, 104, 119, 135, 151, 167, 183, 199, 215, 231
            ]
        );
        // A fractional container fps: floor(7/29.97*2) = 0 -> min_frames 4.
        assert_eq!(
            sample_frame_indices(7, 29.97, 2.0, 4, 100).unwrap(),
            vec![1, 2, 3, 5]
        );
    }

    #[test]
    fn segment_rounding_is_python_half_to_even() {
        // Segment 5/2 = 2.5: np.round(2.5) = 2 (half to even), so the picks
        // are (0 + 2) // 2 = 1 and (2 + 5) // 2 = 3; round-half-up would
        // give [1, 4].
        assert_eq!(
            sample_frame_indices(6, 24.0, 2.0, 2, 100).unwrap(),
            vec![1, 3]
        );
        // Segment 1/2 = 0.5: np.round(0.5) = 0, so both picks land on
        // frame 0; round-half-up would give [0, 1].
        assert_eq!(
            sample_frame_indices(2, 2.0, 2.0, 1, 100).unwrap(),
            vec![0, 0]
        );
        // Segment 3/2 = 1.5: np.round(1.5) = 2.
        assert_eq!(
            sample_frame_indices(4, 24.0, 2.0, 2, 100).unwrap(),
            vec![1, 2]
        );
        // Segment 10/4 = 2.5 again, reached via the min_frames clamp.
        assert_eq!(
            sample_frame_indices(11, 24.0, 2.0, 4, 100).unwrap(),
            vec![1, 3, 6, 9]
        );
    }

    #[test]
    fn count_clamps_to_bounds_and_clip_length() {
        // floor(10000/24*2) = 833 exceeds max_frames: capped at 100.
        let indices = sample_frame_indices(10000, 24.0, 2.0, 4, 100).unwrap();
        assert_eq!(indices.len(), 100);
        assert_eq!(indices[0], 50);
        assert_eq!(indices[49], 4950);
        assert_eq!(indices[99], 9949);
        // floor(8/24*2) = 0 is floored at min_frames.
        assert_eq!(
            sample_frame_indices(8, 24.0, 2.0, 4, 100).unwrap(),
            vec![1, 3, 4, 6]
        );
        // A clip shorter than min_frames yields min(total, min_frames)
        // picks, repeating the tail frame via the total - 1 clamp.
        assert_eq!(
            sample_frame_indices(3, 24.0, 2.0, 4, 100).unwrap(),
            vec![0, 1, 1]
        );
        // A non-positive sample rate takes the reference's `else maximum`
        // branch.
        assert_eq!(
            sample_frame_indices(240, 24.0, 0.0, 4, 100).unwrap().len(),
            100
        );
    }

    #[test]
    fn invalid_metadata_yields_no_indices() {
        assert_eq!(sample_frame_indices(0, 24.0, 2.0, 4, 100), None);
        assert_eq!(sample_frame_indices(240, 0.0, 2.0, 4, 100), None);
        assert_eq!(sample_frame_indices(240, -1.0, 2.0, 4, 100), None);
        assert_eq!(sample_frame_indices(240, f64::NAN, 2.0, 4, 100), None);
    }
}
