// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Image-modality preparation: batch preprocessing and per-item feature
//! build.

use std::sync::Arc;

use llm_multimodal::{
    ImageFetchConfig, ImageFrame, ImageSource, MediaConnector, Modality, PreprocessedEncoderInputs,
    VisionPreprocessingContext,
};
use vllm_engine_core_client::protocol::dtype::ModelDtype;

use super::timing::MM_STAGE_TARGET;
use super::{
    MmCachePins, MmModality, MultimodalModelInfo, PreparedMedia, RawMediaInput,
    VisionModalitySupport,
};
use crate::error::{Error, Result, bail_mm_uuid_reference, multimodal};

/// Forward-kwargs name of the primary image encoder input.
pub(super) const IMAGE_PRIMARY_KEY: &str = "pixel_values";

impl super::ImageLimits {
    fn charge_raster(self, bytes: &[u8], used: &mut u64) -> Result<()> {
        // Use the decoder's header dimensions, before allocating a raster or
        // applying any resize. Match Python's four bytes per source pixel.
        let (width, height) = image::ImageReader::new(std::io::Cursor::new(bytes))
            .with_guessed_format()
            .map_err(|_| Error::InvalidImage("unknown format"))?
            .into_dimensions()
            .map_err(|_| Error::InvalidImage("cannot read dimensions"))?;
        let pixels = u64::from(width) * u64::from(height);
        if self.max_pixels != 0 && pixels > self.max_pixels {
            return Err(Error::InvalidImage("VLLM_MAX_IMAGE_PIXELS exceeded"));
        }
        *used = used.saturating_add(pixels.saturating_mul(4));
        if self.decoded_bytes != 0 && *used > self.decoded_bytes {
            return Err(Error::InvalidImage(
                "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES exceeded",
            ));
        }
        Ok(())
    }
}

impl MultimodalModelInfo {
    /// Decode and preprocess fetched image inputs, as one batch unless the
    /// model takes each image separately or image budgets are set. Skip work on
    /// SHM cache hits.
    #[tracing::instrument(
        name = "mm_stage",
        target = MM_STAGE_TARGET,
        skip_all,
        fields(stage = "preprocess_image")
    )]
    pub(super) async fn prepare_images(
        &self,
        sources: Vec<(RawMediaInput<ImageSource, ImageFetchConfig>, String)>,
        model_dtype: ModelDtype,
        preprocessing_context: VisionPreprocessingContext,
        mm_cache: Option<&MmCachePins>,
    ) -> Result<PreparedMedia> {
        let support = self
            .image
            .as_ref()
            .ok_or_else(|| self.unsupported_modality(MmModality::Image))?;

        self.prepare_media(
            Modality::Image,
            &support.placeholder,
            sources,
            mm_cache,
            |misses| {
                let Some(limits) = self.image_limits else {
                    return Ok(());
                };
                let mut used = 0;
                for (input, _) in misses {
                    let RawMediaInput::Fetched(raw, _) = input else {
                        // Only an explicit reset can invalidate a pinned UUID.
                        bail_mm_uuid_reference!(
                            "Image cache reset during request. Retry with image data."
                        );
                    };
                    limits.charge_raster(&raw.bytes, &mut used)?;
                }
                Ok(())
            },
            async |misses| {
                // A bounded image service releases decoded rasters and processor
                // scratch space between items. Keep the upstream batch path for
                // other models, including processors with cross-image padding.
                let batch_size = if self.image_limits.is_some() || support.spec.separate_items {
                    1
                } else {
                    misses.len()
                };
                let (mut replacements, mut items) = (Vec::new(), Vec::new());
                let mut pending = misses.into_iter();
                while pending.len() > 0 {
                    let (inputs, hashes): (Vec<_>, Vec<_>) =
                        pending.by_ref().take(batch_size).unzip();
                    let frames = futures::future::try_join_all(
                        inputs
                            .into_iter()
                            .zip(&hashes)
                            .map(|(input, key)| self.decode_image_input(input, key)),
                    )
                    .await?;
                    let preprocessed =
                        self.preprocess_images(support, &frames, preprocessing_context).await?;
                    let (batch_replacements, batch_items) = support.spec.build_batch(
                        &self.context,
                        preprocessed,
                        hashes,
                        model_dtype,
                    )?;
                    replacements.extend(batch_replacements);
                    items.extend(batch_items);
                }
                Ok((replacements, items))
            },
        )
        .await
    }

    pub(super) async fn decode_image_input(
        &self,
        input: RawMediaInput<ImageSource, ImageFetchConfig>,
        key: &str,
    ) -> Result<Arc<ImageFrame>> {
        let (raw, cfg) = input
            .resolve_bytes(Modality::Image, |s| {
                self.media_connector.fetch_image_bytes(s)
            })
            .await?;
        let frame = MediaConnector::decode_image(
            raw.bytes,
            cfg.detail,
            cfg.max_long_side_pixel,
            cfg.transparency,
            raw.source,
        )?;
        debug_assert!(key.strip_prefix("content:").is_none_or(|h| frame.hash == h));
        Ok(frame)
    }

    /// Preprocess fetched image frames with the model's resolved vision
    /// processor.
    ///
    /// The processor work is CPU-heavy relative to request wiring, so it runs
    /// in a blocking task and returns owned tensors ready for wire
    /// conversion.
    async fn preprocess_images(
        &self,
        support: &VisionModalitySupport,
        image_frames: &[Arc<ImageFrame>],
        preprocessing_context: VisionPreprocessingContext,
    ) -> Result<PreprocessedEncoderInputs> {
        let processor = Arc::clone(&support.processor);
        let image_frames = image_frames.to_vec();

        // TODO: is it still necessary given that we've already in a dedicated runtime?
        tokio::task::spawn_blocking(move || {
            let images = image_frames
                .iter()
                .map(|frame| frame.image())
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(processor.preprocess_with_context(&images, &preprocessing_context)?)
        })
        .await
        .map_err(|error| multimodal!("image preprocessing task failed: {error}"))?
    }
}
