// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Keep Python's pre-sampled JPEG sequence separate from container decoding.

use std::sync::Arc;

use base64::prelude::{BASE64_STANDARD, Engine as _};
use llm_multimodal::{
    FrameSampling, ImageFrame, MediaConnector, MediaConnectorError, MediaSource, RawMedia,
    VideoClip, VideoFetchConfig, VideoSamplingInfo, VideoSource, data_url::data_url_payload,
};

use super::super::{MediaLimits, RawMediaInput};
use crate::error::{Result, multimodal};

pub(in crate::multimodal) type VideoInput = RawMediaInput<Source, VideoFetchConfig>;

pub(in crate::multimodal) enum Source {
    Container(VideoSource),
    JpegSequence,
}

pub(in crate::multimodal) fn is_sequence(url: &str) -> bool {
    url.split_once(';')
        .is_some_and(|(mime, _)| mime.eq_ignore_ascii_case("data:video/jpeg"))
}

pub(in crate::multimodal) async fn fetch(
    connector: &MediaConnector,
    source: MediaSource,
) -> std::result::Result<RawMedia<Source>, MediaConnectorError> {
    match source {
        MediaSource::DataUrl(url) if is_sequence(&url) => {
            // Preserve frame boundaries for hashing. Only decode on a cache miss.
            Ok(RawMedia {
                bytes: Arc::unwrap_or_clone(url).into(),
                source: Source::JpegSequence,
            })
        }
        _ => {
            let raw = connector.fetch_video_bytes(source).await?;
            Ok(RawMedia {
                bytes: raw.bytes,
                source: Source::Container(raw.source),
            })
        }
    }
}

pub(super) async fn decode(
    connector: &MediaConnector,
    raw: RawMedia<Source>,
    cfg: VideoFetchConfig,
    limits: Option<MediaLimits>,
) -> Result<Arc<VideoClip>> {
    if let Source::Container(source) = raw.source {
        return Ok(connector.decode_video(raw.bytes, cfg, source).await?);
    }
    let url = std::str::from_utf8(&raw.bytes).expect("data URL came from a string");
    let cap = match cfg.sampling {
        FrameSampling::UpTo { max_frames } => max_frames,
        _ => cfg.max_frames,
    };
    let mut images: Vec<Arc<ImageFrame>> = Vec::new();
    let mut used = 0;
    for part in data_url_payload(url)?.split(',').take(cap) {
        // The tracker already charged encoded bytes. Let the connector reserve
        // only decoder memory, as for a fetched video container.
        let bytes = BASE64_STANDARD.decode(part.trim()).map_err(|_| {
            MediaConnectorError::DataUrl("invalid base64 in video/jpeg frame".into())
        })?;
        let image = connector
            .fetch_image(MediaSource::InlineBytes(bytes), Default::default())
            .await?;
        let size = image.size();
        if let Some(limits) = limits {
            limits.charge_pixels(size.width, size.height, &mut used)?;
        }
        if images.first().is_some_and(|first| first.size() != size) {
            return Err(MediaConnectorError::VideoDecode(
                "video/jpeg frames must have equal dimensions".into(),
            )
            .into());
        }
        images.push(image);
    }
    let hash = llm_multimodal::hasher::hash_video_with_sampling(
        &raw.bytes,
        cfg.sample_fps,
        cfg.max_long_side_pixel,
        cfg.sampling,
    );
    tokio::task::spawn_blocking(move || {
        let frames = images
            .into_iter()
            .map(|image| image.image().cloned())
            .collect::<std::result::Result<Vec<_>, _>>()?;
        // Pre-sampled frames have no original stream length. This keeps the
        // model's full-clip sampler from selecting them a second time.
        let sampling = VideoSamplingInfo {
            source_fps: 1.0,
            frame_indices: (0..frames.len()).collect(),
        };
        Ok(Arc::new(
            VideoClip::new_with_sample_fps(frames, raw.bytes, VideoSource::DataUrl, hash, 1.0)
                .with_sampling(Some(sampling)),
        ))
    })
    .await
    .map_err(|error| multimodal!("JPEG sequence decoding task failed: {error}"))?
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(width: u32, level: u8) -> String {
        let pixels = image::RgbImage::from_pixel(width, 16, image::Rgb([level; 3]));
        let mut bytes = Vec::new();
        image::codecs::jpeg::JpegEncoder::new(&mut bytes).encode_image(&pixels).unwrap();
        BASE64_STANDARD.encode(bytes)
    }

    async fn sequence(data: String) -> Result<Arc<VideoClip>> {
        let connector = crate::multimodal::new_media_connector(Default::default())?;
        let source = MediaSource::DataUrl(format!("data:video/jpeg;base64,{data}").into());
        let raw = fetch(&connector, source).await?;
        let cfg = VideoFetchConfig {
            sampling: FrameSampling::UpTo { max_frames: 2 },
            ..Default::default()
        };
        decode(&connector, raw, cfg, None).await
    }

    #[tokio::test]
    async fn jpeg_sequence_keeps_the_ordered_prefix_and_source_times() {
        let clip = sequence(format!("{},{},invalid", frame(16, 0), frame(16, 255))).await.unwrap();
        assert_eq!(clip.frames.len(), 2);
        assert!(clip.frames[0].as_bytes()[0] < clip.frames[1].as_bytes()[0]);
        assert_eq!(clip.source_frame_count, None);
        let sampling = clip.sampling.as_ref().unwrap();
        assert_eq!(sampling.source_fps, 1.0);
        assert_eq!(sampling.frame_indices, [0, 1]);
    }

    #[tokio::test]
    async fn invalid_jpeg_sequences_are_client_errors() {
        let first = frame(16, 0);
        for second in [frame(32, 0), "invalid".into(), String::new()] {
            assert!(
                sequence(format!("{first},{second}"))
                    .await
                    .unwrap_err()
                    .kind()
                    .is_invalid_request()
            );
        }
    }
}
