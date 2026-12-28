// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Flash-Next video sampling and temporal padding.

use llm_multimodal::{FrameSampling, VideoClip, VideoFetchConfig, media::sampled_frame_indices};

/// The Python loader lets the processor resample only when it read every
/// frame. Preserve source indices for the timestamp tokens.
pub(super) fn resample(clip: &mut VideoClip) {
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
