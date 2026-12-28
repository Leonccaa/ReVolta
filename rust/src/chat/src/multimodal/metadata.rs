// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Placeholder metadata from an external encoder. A router can carry
//! the original UUID and the encoder key separately. These items never enter the raw-media cache.

use llm_multimodal::Modality;
use serde_json::Value;
use vllm_engine_core_client::protocol::multimodal::{
    MmBatchedField, MmField, MmFieldElem, MmKwargValue,
};
use vllm_engine_core_client::protocol::tensor::WireTensor;

use super::{MmFeatures, MmModality, MultimodalModelInfo, PreparedMedia, models};
use crate::error::{Result, bail_invalid_preprocessed_multimodal, invalid_preprocessed_multimodal};
use crate::renderer::MediaPartSource;

fn transfer_params(request: &crate::ChatRequest) -> Option<&serde_json::Map<String, Value>> {
    request
        .sampling_params
        .vllm_xargs
        .as_ref()?
        .get("ec_transfer_params")?
        .as_object()
}

pub(super) fn missing_report(request: &crate::ChatRequest) -> bool {
    // The proxy keys reports by the caller's UUID, which can itself
    // be "ec_items". Inspect the reports, not the transfer list.
    transfer_params(request).is_some_and(|params| {
        params.values().any(|entry| {
            entry
                .get("metadata")
                .and_then(Value::as_object)
                .is_some_and(|fields| fields.is_empty())
        })
    })
}

pub(super) struct Reference<'a> {
    pub modality: MmModality,
    pub payload: &'a Value,
    pub key: &'a str,
}

impl<'a> Reference<'a> {
    pub(super) fn new(
        modality: MmModality,
        payload: &'a Value,
        uuid: Option<&'a str>,
    ) -> Result<Self> {
        let Some(key) = uuid.filter(|id| !id.is_empty()) else {
            bail_invalid_preprocessed_multimodal!("metadata-only media requires the encoder uuid");
        };
        Ok(Self {
            modality,
            payload,
            key,
        })
    }
}

// The HTTP router keeps the user UUID in the content and orders ec_items
// by content position. Never substitute an uncorrelated encoder key.
pub(super) fn bind_encoder_keys<'a>(
    request: &'a crate::ChatRequest,
    references: &mut [Reference<'a>],
    media_order: Option<&[MediaPartSource]>,
) -> Result<()> {
    let Some(params) = transfer_params(request) else {
        return Ok(());
    };
    // Legacy references carry the complete key directly.
    let Some(items) = params.get("ec_items").and_then(Value::as_array) else {
        return Ok(());
    };
    if items.len() != references.len() {
        bail_invalid_preprocessed_multimodal!("encoder transfer count does not match media");
    }
    // A renderer can reorder tool results. Pair in source order without
    // changing the order of the placeholders passed to the model.
    let mut indices: Vec<_> = (0..references.len()).collect();
    if let Some(sources) = media_order {
        indices
            .sort_unstable_by_key(|&i| (sources[i].message_index, sources[i].content_part_index));
    }
    for (index, item) in indices.into_iter().zip(items) {
        let reference = &mut references[index];
        let Some(key) = item.get("mm_hash").and_then(Value::as_str) else {
            bail_invalid_preprocessed_multimodal!("missing encoder transfer key");
        };
        let (modality, prefix) = match reference.modality {
            MmModality::Image => ("image", "uuid:"),
            MmModality::Video => ("video", "video-uuid:"),
            _ => bail_invalid_preprocessed_multimodal!("unsupported encoder modality"),
        };
        if key != reference.key && key.strip_prefix(prefix) != Some(reference.key) {
            bail_invalid_preprocessed_multimodal!("encoder transfer key does not match media");
        }
        if params.get(key).and_then(|entry| entry.get("modality")).and_then(Value::as_str)
            != Some(modality)
        {
            bail_invalid_preprocessed_multimodal!("missing or mismatched encoder report");
        }
        reference.key = key;
    }
    Ok(())
}

pub(super) fn batched(value: WireTensor) -> MmFieldElem {
    MmFieldElem {
        data: Some(MmKwargValue::Tensor(value)),
        field: MmField::Batched(MmBatchedField { keep_on_cpu: true }),
    }
}

impl MultimodalModelInfo {
    pub(super) fn prepare_references(
        &self,
        references: Vec<Reference<'_>>,
        ids: &mut Vec<u32>,
        max_len: Option<usize>,
    ) -> Result<MmFeatures> {
        self.validate_modality_limits(references.iter().map(|r| r.modality))?;
        let mut remaining = max_len.ok_or_else(|| {
            invalid_preprocessed_multimodal!("metadata-only media requires max_model_len")
        })?;
        let mut prepared = Vec::new();
        for (kind, support) in [
            (MmModality::Image, &self.image),
            (MmModality::Video, &self.video),
        ] {
            let mut items = Vec::new();
            let mut replacements = Vec::new();
            for reference in references.iter().filter(|r| r.modality == kind) {
                let support = support.as_ref().ok_or_else(|| self.unsupported_modality(kind))?;
                let (replacement, item) =
                    models::prepare_reference(&self.context, support, reference, remaining)?;
                remaining = remaining.checked_sub(replacement.tokens.len()).ok_or_else(|| {
                    invalid_preprocessed_multimodal!("media placeholders exceed max_model_len")
                })?;
                replacements.push(replacement);
                items.push(item);
            }
            if let Some(support) = support
                && !items.is_empty()
            {
                prepared.push(PreparedMedia::from_preprocessed(
                    if kind == MmModality::Image {
                        Modality::Image
                    } else {
                        Modality::Video
                    },
                    support.placeholder.clone(),
                    replacements,
                    items,
                ));
            }
        }
        let mut features = Self::expand_features(prepared, ids, references.len())?;
        for f in &mut features {
            f.is_metadata_only = true;
        }
        Ok(features)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::json;

    use super::super::tests::{QWEN3_IMAGE_PAD_ID, QWEN3_VIDEO_PAD_ID, qwen3_vl_info};
    use super::super::{ModelDtype, Prompt, RenderedPrompt, finalize_rendered_prompt};
    use super::*;
    use crate::{ChatContentPart, ChatMessage, ChatRequest};

    #[tokio::test]
    async fn proxy_metadata_preserves_order_encoder_keys_and_embedding_masks() {
        let info = qwen3_vl_info();
        let image = ChatContentPart::ImageEmbeds {
            image_embeds: json!({"image_grid_thw": [1, 30, 40]}),
            uuid: Some("https://example.com/album/1.png".into()),
        };
        let video = ChatContentPart::VideoEmbeds {
            video_embeds: json!({"video_grid_thw": [4, 6, 8], "timestamps": [0.5,2.5,4.5,6.5]}),
            uuid: Some("second".into()),
        };
        let request = ChatRequest {
            messages: vec![ChatMessage::user(vec![image.clone(), video, image])],
            ..ChatRequest::for_test()
        };
        let rendered = || RenderedPrompt {
            prompt: Prompt::TokenIds(vec![
                QWEN3_IMAGE_PAD_ID,
                151652,
                QWEN3_VIDEO_PAD_ID,
                151653,
                QWEN3_IMAGE_PAD_ID,
            ]),
            media_order: None,
            effective_template_kwargs: HashMap::new(),
        };
        let run = async |r: &ChatRequest, consumer| {
            finalize_rendered_prompt(
                r,
                rendered(),
                Some(&info),
                ModelDtype::Float16,
                Some(4096),
                consumer,
                None,
            )
            .await
        };
        assert!(run(&request, false).await.is_err());
        let (_, features) = run(&request, true).await.unwrap();
        let features = features.unwrap();
        let items: Vec<_> = features
            .iter()
            .map(|feature| {
                assert!(feature.is_metadata_only && !feature.has_encoder_input());
                assert_eq!(feature.mm_hash.as_ref(), Some(&feature.identifier));
                (
                    feature.identifier.as_str(),
                    feature.mm_position.num_embeds().unwrap(),
                )
            })
            .collect();
        assert_eq!(
            items,
            [
                ("https://example.com/album/1.png", 300),
                ("second", 48),
                ("https://example.com/album/1.png", 300)
            ]
        );
    }

    #[test]
    fn router_binds_the_encoder_keys_in_content_order() {
        let check = |items: Value, order: Option<&[MediaPartSource]>| {
            let mut request = ChatRequest::for_test();
            request.sampling_params.vllm_xargs = Some(HashMap::from([(
                "ec_transfer_params".into(),
                json!({
                    "ec_items": items,
                    "uuid:both":{"modality":"image"},
                    "video-uuid:both":{"modality":"video"},
                    "uuid:other":{"modality":"video"}
                }),
            )]));
            let payload = Value::Null;
            let mut refs = [
                Reference::new(MmModality::Image, &payload, Some("both")).unwrap(),
                Reference::new(MmModality::Video, &payload, Some("both")).unwrap(),
            ];
            bind_encoder_keys(&request, &mut refs, order)?;
            Ok::<_, crate::error::Error>(refs.map(|reference| reference.key.to_owned()))
        };
        let image = json!({"mm_hash":"uuid:both"});
        let video = json!({"mm_hash":"video-uuid:both"});
        assert_eq!(
            check(json!([image, video]), None).unwrap(),
            ["uuid:both", "video-uuid:both"]
        );
        let reversed = [3, 2].map(|message_index| MediaPartSource {
            message_index,
            content_part_index: 1,
        });
        assert_eq!(
            check(json!([video, image]), Some(&reversed)).unwrap(),
            ["uuid:both", "video-uuid:both"]
        );
        for items in [
            json!([video, image]),
            json!([image]),
            json!([image, {}]),
            json!([image,{"mm_hash":"uuid:other"}]),
        ] {
            assert!(check(items, None).unwrap_err().kind().is_invalid_request());
        }
    }

    #[tokio::test]
    async fn evicted_encoding_is_retryable_before_fetching_raw_media() {
        let mut request = ChatRequest {
            messages: vec![ChatMessage::user(vec![ChatContentPart::image_url(
                "unused",
            )])],
            ..ChatRequest::for_test()
        };
        request.sampling_params.vllm_xargs = Some(HashMap::from([(
            "ec_transfer_params".into(),
            json!({"ec_items":[{"mm_hash":"A"}],"A":{"metadata":{},"modality":"image"}}),
        )]));
        let rendered = RenderedPrompt {
            prompt: Prompt::TokenIds(vec![QWEN3_IMAGE_PAD_ID]),
            media_order: None,
            effective_template_kwargs: HashMap::new(),
        };
        let error = finalize_rendered_prompt(
            &request,
            rendered,
            Some(&qwen3_vl_info()),
            ModelDtype::Float16,
            Some(4096),
            true,
            None,
        )
        .await
        .unwrap_err();
        assert_eq!(error.kind(), crate::error::ErrorKind::Internal);
        assert!(error.to_string().contains("external encoder result unavailable"));
    }

    #[test]
    fn encoder_key_named_ec_items_can_replace_the_transfer_list() {
        let mut request = ChatRequest::for_test();
        for (first, second, missing) in [
            (true, false, true),
            (false, true, true),
            (true, true, false),
        ] {
            let report = |live| {
                if live {
                    json!({"image_grid_thw":[1,2,2]})
                } else {
                    json!({})
                }
            };
            let params = json!({
                "ec_items":{"metadata":report(first)},
                "other":{"metadata":report(second)}
            });
            request.sampling_params.vllm_xargs =
                Some(HashMap::from([("ec_transfer_params".into(), params)]));
            assert_eq!(missing_report(&request), missing);
        }
    }

    #[test]
    fn invalid_metadata_is_rejected_before_expansion() {
        let info = qwen3_vl_info();
        for key in [None, Some("")] {
            assert!(Reference::new(MmModality::Image, &Value::Null, key).is_err());
        }
        for payload in [
            json!({"video_grid_thw": [1,6,8], "timestamps":[]}),
            json!({"video_grid_thw": [1,6,8], "timestamps":[-1.0]}),
            json!({"video_grid_thw": [1,3,8], "timestamps":[0.5]}),
            json!({"video_grid_thw": [1,65536,65536], "timestamps":[0.5]}),
            json!({"video_grid_thw": [1,6,8], "timestamps":[0.5], "pixel_values":[]}),
        ] {
            let reference = Reference::new(MmModality::Video, &payload, Some("video")).unwrap();
            let mut ids = vec![QWEN3_VIDEO_PAD_ID];
            assert!(info.prepare_references(vec![reference], &mut ids, Some(4096)).is_err());
            assert_eq!(ids, [QWEN3_VIDEO_PAD_ID]);
        }
    }
}
