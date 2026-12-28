// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Flash-Next video sampling and temporal padding.

use llm_multimodal::{
    FrameSampling, PreProcessorConfig, VideoClip, VideoFetchConfig, media::sampled_frame_indices,
};

use super::super::registry::VideoPolicy;

pub(super) fn video_policy(config: &PreProcessorConfig) -> VideoPolicy {
    let max_frames = config.get_extra::<usize>("num_frames").filter(|n| *n > 0);
    VideoPolicy {
        sampling: max_frames.map(|max_frames| FrameSampling::UpTo { max_frames }),
        resample: max_frames.map(|_| resample as fn(&mut VideoClip)),
        // The checkpoint computes its resize grid from complete temporal
        // groups, including when the loader uses the upstream frame count.
        pad_before_resize: true,
    }
}

/// The Python loader lets the processor resample only when it read every
/// frame. Preserve source indices for the timestamp tokens.
fn resample(clip: &mut VideoClip) {
    let Some(sampling) = &mut clip.sampling else {
        return;
    };
    let count = sampling.frame_indices.len();
    if count == 0 || !sampling.frame_indices.iter().copied().eq(0..count) {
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
        for (fps, picked, expected) in [
            (8., vec![0, 1, 2, 3, 4], vec![0, 1, 3, 4]),
            (1., vec![0, 1, 2, 3, 4], vec![0, 1, 2, 3, 4]),
            (8., vec![0, 2, 4, 6, 8], vec![0, 2, 4, 6, 8]),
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
            resample(&mut clip);
            assert_eq!(clip.sampling.unwrap().frame_indices, expected);
            assert_eq!(
                clip.frames.iter().map(|f| f.width() as usize - 1).collect::<Vec<_>>(),
                expected
            );
        }
    }
}
