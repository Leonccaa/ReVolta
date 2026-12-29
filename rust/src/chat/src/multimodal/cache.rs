// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Prepare multimodal items using the SHM processor cache.

use std::collections::{HashMap, hash_map::Entry};
use std::sync::Arc;

use itertools::izip;
use llm_multimodal::{Modality, PromptReplacement};
#[cfg(test)]
use vllm_engine_core_client::protocol::multimodal::MmKwargsItem;

#[cfg(test)]
use super::MmProcessorCache;
use super::{
    MmCacheItem, MmCachePins, MultimodalModelInfo, PreparedItem, PreparedMedia, RawMediaInput,
    ResolvedPlaceholder,
};
use crate::error::Result;

pub(super) struct MediaPlan<'a, S> {
    cache: Option<&'a MmCachePins>,
    pub(super) image_digests: Vec<Option<Arc<str>>>,
    pub(super) pending: Vec<(S, String)>,
    slots: Vec<Option<(Arc<PromptReplacement>, PreparedItem)>>,
    positions: Vec<(usize, Vec<usize>, usize)>,
    hits: usize,
}

impl<S> MediaPlan<'_, S> {
    pub(super) fn is_empty(&self) -> bool {
        self.slots.is_empty() && self.pending.is_empty()
    }
}

impl MultimodalModelInfo {
    /// Nemotron-H Omni's image resolution depends on the request token budget,
    /// which the cache key does not include.
    // TODO: use a processor capability flag once llm-multimodal exposes one.
    pub(super) fn mm_cache_for<'a>(
        &self,
        modality: Modality,
        cache: Option<&'a MmCachePins>,
    ) -> Option<&'a MmCachePins> {
        let cache = cache?;
        if modality == Modality::Image
            && self.image.as_ref().is_some_and(|image| {
                matches!(image.spec.raw.name(), "nemotron_omni" | "nemotron_vl")
            })
        {
            return None;
        }
        Some(cache)
    }

    pub(super) fn plan_media<'a, S, Cfg>(
        &self,
        modality: Modality,
        sources: Vec<(RawMediaInput<S, Cfg>, String)>,
        mm_cache: Option<&'a MmCachePins>,
    ) -> MediaPlan<'a, RawMediaInput<S, Cfg>> {
        let Some(cache) = self.mm_cache_for(modality, mm_cache) else {
            return MediaPlan {
                image_digests: Vec::new(),
                cache: None,
                pending: sources,
                slots: vec![],
                positions: vec![],
                hits: 0,
            };
        };
        let count = sources.len();
        let mut slots = vec![None; count];
        let mut pending = Vec::new();
        let mut positions: Vec<(usize, Vec<usize>, usize)> = Vec::new();
        let mut content_misses = HashMap::<String, usize>::new();
        let mut hits = 0;
        for (index, (media, key)) in sources.into_iter().enumerate() {
            if let Some(MmCacheItem {
                data, replacement, ..
            }) = cache.get_cached(&key)
            {
                slots[index] = Some((replacement, PreparedItem { data, mm_hash: key }));
                hits += 1;
                continue;
            }
            // A client UUID can name different media within the same cold batch.
            if count > 1 && key.starts_with("content:") {
                match content_misses.entry(key.clone()) {
                    Entry::Occupied(entry) => {
                        let (_, duplicates, _) = &mut positions[*entry.get()];
                        duplicates.push(index);
                        continue;
                    }
                    Entry::Vacant(entry) => {
                        entry.insert(pending.len());
                    }
                }
            }
            let encoded_bytes = match &media {
                RawMediaInput::Fetched(_, _, bytes) => *bytes,
                RawMediaInput::Deferred { .. } => 0,
            };
            pending.push((media, key));
            positions.push((index, Vec::new(), encoded_bytes));
        }

        MediaPlan {
            image_digests: Vec::new(),
            cache: Some(cache),
            pending,
            slots,
            positions,
            hits,
        }
    }

    /// Prepare one modality in request order, computing only cache misses.
    pub(super) async fn prepare_media<S, Fut>(
        &self,
        modality: Modality,
        placeholder: &ResolvedPlaceholder,
        plan: MediaPlan<'_, S>,
        mut compute: impl FnMut(Vec<(S, String)>) -> Fut,
    ) -> Result<PreparedMedia>
    where
        Fut: Future<Output = Result<(Vec<PromptReplacement>, Vec<PreparedItem>)>>,
    {
        let MediaPlan {
            image_digests,
            cache,
            pending,
            mut slots,
            positions,
            mut hits,
        } = plan;
        let Some(cache) = cache else {
            let (replacements, items) = compute(pending).await?;
            return Ok(PreparedMedia::from_preprocessed(
                modality,
                placeholder.clone(),
                replacements,
                items,
            ));
        };
        let count = slots.len();
        // Store each bounded image before building the next tensor. Keep
        // batch preprocessing for models with cross-item dependencies.
        let mut pending = pending.into_iter();
        let mut positions = positions.into_iter();
        while pending.len() > 0 {
            let n = if self.media_limits.is_some() && modality == Modality::Image {
                1
            } else {
                pending.len()
            };
            let (replacements, items) = compute(pending.by_ref().take(n).collect()).await?;
            for ((first, duplicates, encoded_bytes), replacement, mut item) in
                izip!(positions.by_ref().take(n), replacements, items)
            {
                let MmCacheItem {
                    data, replacement, ..
                } = cache.put_or_inline(
                    &item.mm_hash,
                    MmCacheItem {
                        data: item.data,
                        replacement: Arc::new(replacement),
                        image_digest: image_digests.get(first).cloned().flatten(),
                        encoded_bytes,
                    },
                );
                item.data = data;
                // As in Python, a repeated item hits the first one's entry,
                // unless that one could not be cached.
                if !duplicates.is_empty() && cache.is_cached(&item.mm_hash) {
                    hits += duplicates.len();
                }
                for index in duplicates {
                    slots[index] = Some((Arc::clone(&replacement), item.clone()));
                }
                slots[first] = Some((replacement, item));
            }
        }
        // Like Python, count only media that was prepared successfully.
        cache.record_lookups(count, hits);
        let (replacements, items) =
            slots.into_iter().map(|slot| slot.expect("one result per media item")).unzip();
        Ok(PreparedMedia {
            modality,
            placeholder: placeholder.clone(),
            replacements,
            items,
        })
    }
}

/// 64x64 solid-color PNG.
#[cfg(test)]
pub(super) const TEST_PNG_BASE64: &str = "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAeklEQVR4nO3PUQkAIBTAwBfNaEYzmiH8OITBAtxm7fN1wwUNaEEDWtCAFjSgBQ1oQQNa0IAWNKAFDWhBA1rQgBY0oAUNaEEDWtCAFjSgBQ1oQQNa0IAWNKAFDWhBA1rQgBY0oAUNaEEDWtCAFjSgBQ1oQQNa0IAWPHYBHsYBafyS08sAAAAASUVORK5CYII=";

#[cfg(test)]
pub(super) fn test_shm_cache() -> Arc<MmProcessorCache> {
    let cache = MmProcessorCache::create(vllm_mm_cache::MmCacheConfig {
        shm_name: vllm_mm_cache::MmCacheConfig::unique_shm_name(),
        data_buffer_size: 16 * 1024 * 1024,
        max_object_size: 4 * 1024 * 1024,
    })
    .expect("shm cache should be created");
    cache.set_n_readers(1);
    Arc::new(cache)
}

#[cfg(test)]
pub(super) fn is_address_item(item: &MmKwargsItem) -> bool {
    item.contains_key("address")
        && item.contains_key("monotonic_id")
        && item.contains_key("signature")
}

#[cfg(test)]
pub(super) mod tests {
    use llm_multimodal::{FrameSampling, MediaContentPart, TransparencyPolicy, hasher};
    use thiserror_ext::AsReport as _;
    use vllm_engine_core_client::protocol::dtype::ModelDtype;
    use vllm_engine_core_client::protocol::multimodal::{MmFeatures, MmKwargValue, MmKwargsItem};

    use super::super::tests::{
        QWEN3_IMAGE_PAD_ID, kimi_k3_info, muse_spark_info, nemotron_omni_info, qwen3_vl_info,
    };
    use super::*;

    fn address_of(item: &MmKwargsItem) -> (i64, i64) {
        let get = |key: &str| match item[key].data {
            Some(MmKwargValue::Int(value)) => value,
            _ => panic!("address item `{key}` should be an int"),
        };
        (get("address"), get("monotonic_id"))
    }

    fn entry(data: MmKwargsItem, replacement: Arc<PromptReplacement>) -> MmCacheItem {
        MmCacheItem {
            data,
            replacement,
            image_digest: None,
            encoded_bytes: 0,
        }
    }

    fn input(i: usize) -> RawMediaInput<usize> {
        RawMediaInput::Fetched(
            llm_multimodal::RawMedia {
                bytes: Default::default(),
                source: i,
            },
            (),
            i + 1,
        )
    }

    fn test_replacement() -> PromptReplacement {
        PromptReplacement::sequence(Modality::Image, "<|image_pad|>", vec![151_655; 2])
    }

    fn test_item(value: i64) -> MmKwargsItem {
        MmKwargsItem::from([(
            "pixel_values".to_string(),
            vllm_engine_core_client::protocol::multimodal::MmFieldElem {
                data: Some(MmKwargValue::Int(value)),
                field: vllm_engine_core_client::protocol::multimodal::MmField::Batched(
                    vllm_engine_core_client::protocol::multimodal::MmBatchedField {
                        keep_on_cpu: false,
                    },
                ),
            },
        )])
    }

    /// The query and hit counts of engine 0.
    fn mm_cache_counts(metrics: &vllm_metrics::Metrics) -> (u64, u64) {
        let labels = vllm_metrics::EngineLabels {
            model_name: "model".to_string(),
            engine: 0,
        };
        let count = |family: &vllm_metrics::Family<_, vllm_metrics::U64Counter>| {
            family.get_or_create(&labels).get()
        };
        (
            count(&metrics.mm_cache.queries),
            count(&metrics.mm_cache.hits),
        )
    }

    fn tensor_item(n: usize) -> MmCacheItem {
        use vllm_engine_core_client::protocol::tensor::WireTensor;

        let tensor = WireTensor::from_i64(vec![n], vec![1; n]).unwrap();
        entry(
            MmKwargsItem::from([(
                "pixel_values".into(),
                super::super::metadata::batched(tensor),
            )]),
            Arc::new(test_replacement()),
        )
    }

    #[test]
    fn inline_lru_reset_clears_recent_rate_but_keeps_counters() {
        let metrics = vllm_metrics::Metrics::new();
        let history = super::super::tier::history(16);
        history.lock().unwrap().metrics = Some(metrics.mm_cache.resolve("model", 0));
        let recent = metrics.mm_cache.recent.get_or_create_owned(&vllm_metrics::EngineLabels {
            model_name: "model".to_string(),
            engine: 0,
        });
        let rate = || vllm_metrics::CachingMetrics::hit_rate_percent([&recent]);
        let request = || MmCachePins::new(None, Some(history.clone())).unwrap();
        request().record_lookups(2, 1);
        assert_eq!(rate(), Some(50.0));
        request().clear();
        assert_eq!(rate(), None);
        request().record_lookups(1, 0);
        assert_eq!(rate(), Some(0.0));
        assert_eq!(mm_cache_counts(&metrics), (3, 1));
    }

    #[test]
    fn lru_reset_keeps_the_handle_valid_through_the_last_sample() {
        use vllm_engine_core_client::protocol::multimodal::{
            MmFeatureSpec, MmModality, PlaceholderRange,
        };
        use vllm_mm_cache::MmHandouts;

        let cache = test_shm_cache();
        let history = super::super::tier::history(16);
        let request = || MmCachePins::new(Some(&cache), Some(history.clone())).unwrap();
        let key = "uuid:a";
        let mut features = vec![MmFeatureSpec {
            data: Some(test_item(1)),
            modality: MmModality::Image,
            identifier: key.into(),
            mm_position: PlaceholderRange {
                offset: 0,
                length: 1,
                is_embed: None,
            },
            mm_hash: None,
            is_metadata_only: false,
        }];
        let warmup = request();
        warmup.put_or_inline(key, entry(test_item(1), Arc::new(test_replacement())));
        warmup.publish(Some(&mut features));
        drop(warmup);
        let delayed = request();
        let hit = delayed.get_cached(key).unwrap();
        assert!(is_address_item(&hit.data));
        features[0].data = Some(hit.data);
        cache.hand_out(&features).unwrap();
        request().clear();
        assert!(!request().is_cached(key));
        cache.hand_out(&features).unwrap();
        drop(delayed);
        assert!(!cache.is_cached(key));
        assert!(cache.hand_out(&features).is_err());
    }

    #[test]
    fn lru_does_not_republish_an_evicted_hit() {
        let history = super::super::tier::history(8);
        let request = || MmCachePins::new(None, Some(history.clone())).unwrap();
        let insert = |key| {
            let current = request();
            current.put_or_inline(key, tensor_item(1));
            current.publish(None);
        };
        insert("uuid:a");
        let delayed = request();
        assert!(delayed.get_cached("uuid:a").is_some());
        insert("uuid:b");
        insert("uuid:a");
        insert("uuid:c");
        delayed.publish(None);
        assert!(!request().is_cached("uuid:a"));
        assert!(request().is_cached("uuid:c"));
    }

    #[test]
    fn lru_orders_mixed_keys_without_the_transport_prefix() {
        let history = super::super::tier::history(8);
        let request = || MmCachePins::new(None, Some(history.clone())).unwrap();
        let batch = request();
        batch.put_or_inline("uuid:b", tensor_item(1));
        batch.put_or_inline("content:0123", tensor_item(1));
        batch.publish(None);
        assert!(request().is_cached("uuid:b"));
        assert!(!request().is_cached("content:0123"));
    }

    #[test]
    fn lru_counts_tensor_bytes_and_keeps_hits_ahead_of_new_entries() {
        let lru = super::super::tier::history(16);
        let request = || MmCachePins::new(None, Some(lru.clone())).unwrap();
        let first = request();
        first.put_or_inline("uuid:a", tensor_item(1));
        first.put_or_inline("uuid:b", tensor_item(1));
        first.publish(None);

        let second = request();
        second.put_or_inline("uuid:c", tensor_item(1));
        assert!(second.get_cached("uuid:a").is_some());
        second.publish(None);
        let oversized = request();
        oversized.put_or_inline("uuid:d", tensor_item(3));
        oversized.publish(None);

        let lookup = request();
        assert!(lookup.is_cached("uuid:a"));
        assert!(!lookup.is_cached("uuid:b"));
        assert!(lookup.is_cached("uuid:c"));
        assert!(!lookup.is_cached("uuid:d"));
    }

    #[test]
    fn late_miss_cannot_replace_a_newer_cached_uuid() {
        let lru = super::super::tier::history(1024);
        let request = || MmCachePins::new(None, Some(lru.clone())).unwrap();
        let old = request();
        old.put_or_inline("uuid:a", entry(test_item(1), Arc::new(test_replacement())));
        let fresh = request();
        fresh.put_or_inline("uuid:a", entry(test_item(2), Arc::new(test_replacement())));
        fresh.publish(None);
        old.publish(None);
        let item = request().get_cached("uuid:a").unwrap();
        assert!(matches!(
            item.data["pixel_values"].data,
            Some(MmKwargValue::Int(2))
        ));
    }

    #[test]
    fn reset_blocks_late_lru_publication_under_a_reused_uuid() {
        use super::super::tier::{MmCachePins, history};

        let lru = history(1024);
        let request = || MmCachePins::new(None, Some(lru.clone())).unwrap();
        let image = |v| entry(test_item(v), Arc::new(test_replacement()));
        let old = request();
        old.put_or_inline("uuid:a", image(1));
        old.publish(None);
        let delayed = request();
        assert!(delayed.get_cached("uuid:a").is_some());
        delayed.put_or_inline("uuid:b", image(2));
        request().clear();
        let fresh = request();
        fresh.put_or_inline("uuid:a", image(3));
        fresh.publish(None);
        // A warm UUID may have been resolved before another URL finished loading.
        let pinned = delayed.get_cached("uuid:a").unwrap();
        assert!(matches!(
            pinned.data["pixel_values"].data,
            Some(MmKwargValue::Int(1))
        ));
        delayed.publish(None);
        let lookup = request();
        assert!(!lookup.is_cached("uuid:b"));
        let item = lookup.get_cached("uuid:a").unwrap();
        assert!(matches!(
            item.data["pixel_values"].data,
            Some(MmKwargValue::Int(3))
        ));
    }

    #[test]
    fn duplicate_put_preserves_cached_replacement_and_address() {
        let pins = test_shm_cache().pins();
        let MmCacheItem {
            data: sent,
            replacement,
            ..
        } = pins.put_or_inline(
            "uuid:uuid-1",
            entry(test_item(11), Arc::new(test_replacement())),
        );
        assert!(is_address_item(&sent));

        let mut other_replacement = test_replacement();
        other_replacement.tokens.push(151_655);
        let other_replacement = Arc::new(other_replacement);
        let MmCacheItem {
            data: inline,
            replacement: inline_replacement,
            ..
        } = pins.put_or_inline(
            "uuid:uuid-1",
            entry(test_item(22), Arc::clone(&other_replacement)),
        );
        assert_eq!(inline, test_item(22));
        assert!(Arc::ptr_eq(&inline_replacement, &other_replacement));

        let Some(MmCacheItem {
            data: hit,
            replacement: cached_replacement,
            ..
        }) = pins.get_cached("uuid:uuid-1")
        else {
            panic!("uuid-1 should be cached");
        };
        assert!(Arc::ptr_eq(&cached_replacement, &replacement));
        assert_eq!(hit, sent);
    }

    #[tokio::test]
    async fn cold_content_duplicates_share_one_result_in_request_order() {
        let cache = test_shm_cache();
        let metrics = vllm_metrics::Metrics::new();
        cache.set_metrics(metrics.mm_cache.resolve("model", 0));
        let pins = MmCachePins::new(Some(&cache), None).unwrap();
        let hot = pins
            .put_or_inline(
                "content:hot",
                entry(test_item(0), Arc::new(test_replacement())),
            )
            .data;
        let info = qwen3_vl_info();
        let placeholder = &info.image.as_ref().unwrap().placeholder;
        let keys = ["content:a", "uuid:b", "content:hot", "content:a", "uuid:b"];
        let sources = keys.iter().enumerate().map(|(i, key)| (input(i), key.to_string())).collect();
        let PreparedMedia {
            replacements,
            items,
            ..
        } = info
            .prepare_media(
                Modality::Image,
                placeholder,
                info.plan_media(Modality::Image, sources, Some(&pins)),
                async |misses| {
                    assert_eq!(misses.len(), 3);
                    Ok(misses
                        .into_iter()
                        .zip([0, 1, 4])
                        .map(|((input, mm_hash), i)| {
                            let RawMediaInput::Fetched(raw, ..) = input else {
                                panic!("expected cold input")
                            };
                            assert_eq!(raw.source, i);
                            (
                                test_replacement(),
                                PreparedItem {
                                    data: test_item(i as i64),
                                    mm_hash,
                                },
                            )
                        })
                        .unzip())
                },
            )
            .await
            .unwrap();

        assert_eq!(
            items.iter().map(|item| item.mm_hash.as_str()).collect::<Vec<_>>(),
            keys
        );
        assert_eq!(pins.get_cached("uuid:b").unwrap().encoded_bytes, 2);
        assert_eq!(items[2].data, hot);
        assert!(is_address_item(&items[0].data));
        assert_eq!(items[0].data, items[3].data);
        assert!(Arc::ptr_eq(&replacements[0], &replacements[3]));
        assert!(is_address_item(&items[1].data));
        assert_eq!(items[4].data, test_item(4));

        // The hits are `content:hot` and the second `content:a`.
        assert_eq!(mm_cache_counts(&metrics), (5, 2));
    }

    #[tokio::test]
    async fn failed_preparation_counts_no_lookups() {
        let cache = test_shm_cache();
        let metrics = vllm_metrics::Metrics::new();
        cache.set_metrics(metrics.mm_cache.resolve("model", 0));
        let info = qwen3_vl_info();
        let result = info
            .prepare_media(
                Modality::Image,
                &info.image.as_ref().unwrap().placeholder,
                info.plan_media(
                    Modality::Image,
                    vec![(input(0), "content:a".to_string())],
                    MmCachePins::new(Some(&cache), None).as_ref(),
                ),
                async |_| Err(crate::Error::Multimodal("undecodable image".to_string())),
            )
            .await;
        assert!(result.is_err());
        assert_eq!(mm_cache_counts(&metrics), (0, 0));
    }

    #[tokio::test]
    async fn oversize_repeated_images_match_uncached_features_and_prompt() {
        let shm = Arc::new(
            MmProcessorCache::create(vllm_mm_cache::MmCacheConfig {
                shm_name: vllm_mm_cache::MmCacheConfig::unique_shm_name(),
                data_buffer_size: 4096,
                max_object_size: 1,
            })
            .unwrap(),
        );
        shm.set_n_readers(1);
        let metrics = vllm_metrics::Metrics::new();
        shm.set_metrics(metrics.mm_cache.resolve("model", 0));
        let prepare = async |cache: Option<&MmCachePins>| {
            let media = MediaContentPart::ImageUrl {
                max_long_side_pixel: None,
                url: format!("data:image/png;base64,{TEST_PNG_BASE64}").into(),
                detail: None,
                uuid: None,
            };
            let mut tokens = vec![1, QWEN3_IMAGE_PAD_ID, 2, QWEN3_IMAGE_PAD_ID, 3];
            let features = qwen3_vl_info()
                .prepare_multimodal(
                    vec![media.clone(), media],
                    &mut tokens,
                    ModelDtype::Float32,
                    None,
                    cache,
                )
                .await
                .unwrap();
            (tokens, features)
        };
        assert_eq!(
            prepare(MmCachePins::new(Some(&shm), None).as_ref()).await,
            prepare(None).await
        );
        // The second image reuses the first one's result, not a cached item.
        assert_eq!(mm_cache_counts(&metrics), (2, 0));
    }

    /// Both prepares fetch the image. The second one reuses the
    /// cached address and replacement instead of re-preprocessing or
    /// re-putting it, which would produce inline data for the duplicate key.
    #[tokio::test]
    async fn image_cache_hit_reuses_address_and_replacement_after_fetch() {
        let shm = test_shm_cache();
        let info = qwen3_vl_info();
        let prepare = async |uuid| {
            let media_part = MediaContentPart::ImageUrl {
                max_long_side_pixel: None,
                url: format!("data:image/png;base64,{TEST_PNG_BASE64}").into(),
                detail: None,
                uuid,
            };
            let mut tokens = vec![1, QWEN3_IMAGE_PAD_ID, 2];
            let [feature] = info
                .prepare_multimodal(
                    vec![media_part],
                    &mut tokens,
                    ModelDtype::Float32,
                    None,
                    MmCachePins::new(Some(&shm), None).as_ref(),
                )
                .await
                .unwrap()
                .try_into()
                .unwrap();
            assert!(is_address_item(feature.data.as_ref().unwrap()));
            assert!(
                shm.is_cached(feature.mm_hash.as_deref().unwrap()),
                "SHM key must match feature mm_hash"
            );
            (tokens, feature)
        };

        let by_content = prepare(None).await;
        let content_key = by_content.1.mm_hash.as_deref().unwrap();
        let uuid = content_key.strip_prefix("content:").unwrap().to_owned();
        let by_uuid = prepare(Some(uuid.clone())).await;
        assert_eq!(
            by_uuid.1.mm_hash.as_deref().unwrap(),
            format!("uuid:{uuid}")
        );
        assert_ne!(
            address_of(by_content.1.data.as_ref().unwrap()),
            address_of(by_uuid.1.data.as_ref().unwrap())
        );

        assert_eq!(prepare(None).await, by_content);
        assert_eq!(prepare(Some(uuid)).await, by_uuid);
    }

    const INVALID_BYTES: &[u8] = b"not-valid-media";
    const INVALID_B64: &str = "bm90LXZhbGlkLW1lZGlh";

    fn img_url(url: impl Into<String>, uuid: Option<&str>) -> MediaContentPart {
        MediaContentPart::ImageUrl {
            url: Arc::new(url.into()),
            detail: None,
            uuid: uuid.map(str::to_owned),
            max_long_side_pixel: None,
        }
    }

    fn vid_url(url: impl Into<String>, uuid: Option<&str>, fps: Option<f64>) -> MediaContentPart {
        MediaContentPart::VideoUrl {
            url: Arc::new(url.into()),
            detail: None,
            uuid: uuid.map(str::to_owned),
            fps,
            max_long_side_pixel: None,
        }
    }

    fn seed(
        info: &MultimodalModelInfo,
        cache: &Arc<MmProcessorCache>,
        key: &str,
        m: Modality,
    ) -> (MmKwargsItem, u32) {
        let tok = match m {
            Modality::Image => info.image.as_ref().unwrap().placeholder.embed_token_id,
            Modality::Video => info.video.as_ref().unwrap().placeholder.embed_token_id,
            Modality::Audio => info.audio.as_ref().unwrap().placeholder.embed_token_id,
            Modality::ImageEmbeds => unreachable!(),
        };
        let ph = info.placeholder_token(m).unwrap();
        let repl = Arc::new(PromptReplacement::sequence(m, ph, vec![tok as i32; 2]));
        let sent = cache.pins().put_or_inline(key, entry(test_item(1), repl)).data;
        assert!(is_address_item(&sent));
        (sent, tok)
    }

    async fn prepare_with(
        info: &MultimodalModelInfo,
        parts: Vec<MediaContentPart>,
        tokens: &[u32],
        cache: Option<&Arc<MmProcessorCache>>,
    ) -> Result<MmFeatures> {
        let mut tokens = tokens.to_vec();
        let pins = MmCachePins::new(cache, None);
        info.prepare_multimodal(parts, &mut tokens, ModelDtype::Float32, None, pins.as_ref())
            .await
    }

    #[tokio::test]
    async fn failed_image_batches_do_not_commit_history_even_on_a_warm_retry() {
        let mut info = qwen3_vl_info();
        info.media_limits = Some(super::super::MediaLimits {
            max_new_images: Some(2),
            max_items: 0,
            max_pixels: 0,
            encoded_bytes: 0,
            download_bytes: 0,
            decoded_bytes: 0,
            fetch_timeout_secs: 5,
            video_fetch_timeout_secs: 30,
        });
        let cache = test_shm_cache();
        let image = || {
            img_url(
                format!("data:image/png;base64,{TEST_PNG_BASE64}"),
                Some("a"),
            )
        };
        // The truncated second PNG has readable dimensions but no complete raster.
        let broken = img_url(
            format!("data:image/png;base64,{}", &TEST_PNG_BASE64[..60]),
            None,
        );
        let result = prepare_with(
            &info,
            vec![image(), broken],
            &[QWEN3_IMAGE_PAD_ID; 2],
            Some(&cache),
        )
        .await;
        assert!(result.is_err());
        assert!(cache.is_cached("uuid:a"));
        assert!(info.seen_images.lock().unwrap().is_empty());

        // Both inline and cached paths must finish placeholder validation.
        for shm in [None, Some(&cache)] {
            assert!(prepare_with(&info, vec![image()], &[1], shm).await.is_err());
            assert!(info.seen_images.lock().unwrap().is_empty());
        }
        // The cached UUID still counts until a batch is accepted, even when
        // the retry omits the bytes. A pinned hit never fetches them again.
        let reference = || img_url("", Some("a"));
        info.media_limits.as_mut().unwrap().max_new_images = Some(0);
        let over = prepare_with(
            &info,
            vec![reference()],
            &[QWEN3_IMAGE_PAD_ID],
            Some(&cache),
        )
        .await
        .unwrap_err();
        assert!(over.to_string().contains("At most 0 new images"));
        info.media_limits.as_mut().unwrap().max_new_images = Some(1);
        prepare_with(
            &info,
            vec![reference()],
            &[QWEN3_IMAGE_PAD_ID],
            Some(&cache),
        )
        .await
        .unwrap();
        assert_eq!(info.seen_images.lock().unwrap().len(), 1);
        // A warm UUID avoids decoding, but resending the PNG still costs input bytes.
        use base64::Engine as _;
        let bytes = base64::prelude::BASE64_STANDARD.decode(TEST_PNG_BASE64).unwrap().len() as u64;
        info.media_limits.as_mut().unwrap().encoded_bytes = bytes - 1;
        let over = prepare_with(&info, vec![image()], &[QWEN3_IMAGE_PAD_ID], Some(&cache))
            .await
            .unwrap_err();
        assert!(over.to_string().contains("VLLM_MAX_MEDIA_REQUEST_BYTES"));
        info.media_limits.as_mut().unwrap().encoded_bytes = bytes;
        prepare_with(&info, vec![image()], &[QWEN3_IMAGE_PAD_ID], Some(&cache))
            .await
            .unwrap();
        assert_eq!(info.seen_images.lock().unwrap().len(), 1);
        cache.clear();
        let limits = info.media_limits.as_mut().unwrap();
        limits.max_new_images = Some(0);
        limits.encoded_bytes = 0;
        let same_bytes = img_url(format!("data:image/png;base64,{TEST_PNG_BASE64}"), None);
        prepare_with(&info, vec![same_bytes], &[QWEN3_IMAGE_PAD_ID], None)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn supervised_images_share_one_budget_and_plan_cold_uuids_together() {
        let cache = test_shm_cache();
        let mut info = qwen3_vl_info();
        let mut limits = super::super::MediaLimits {
            max_pixels: 0,
            encoded_bytes: 0,
            download_bytes: 0,
            decoded_bytes: 64 * 64 * 4,
            fetch_timeout_secs: 5,
            max_new_images: None,
            max_items: 0,
            video_fetch_timeout_secs: 30,
        };
        let part = || {
            img_url(
                format!("data:image/png;base64,{TEST_PNG_BASE64}"),
                Some("img"),
            )
        };
        let tokens = [1, QWEN3_IMAGE_PAD_ID, 2, QWEN3_IMAGE_PAD_ID, 3];
        info.media_limits = Some(limits);
        for _ in 0..2 {
            let error = prepare_with(&info, vec![part(), part()], &tokens, Some(&cache))
                .await
                .unwrap_err();
            assert!(error.to_string().contains("VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES"));
            assert_eq!(cache.cached_len(), 0);
        }
        limits.decoded_bytes *= 2;
        info.media_limits = Some(limits);
        let items = prepare_with(&info, vec![part(), part()], &tokens, Some(&cache)).await.unwrap();
        assert!(is_address_item(items[0].data.as_ref().unwrap()));
        assert!(!is_address_item(items[1].data.as_ref().unwrap()));
    }

    #[tokio::test]
    async fn supervised_uuid_miss_after_reset_does_not_refetch() {
        let cache = test_shm_cache();
        let mut info = qwen3_vl_info();
        info.media_limits = Some(super::super::MediaLimits {
            max_pixels: 0,
            encoded_bytes: 0,
            download_bytes: 0,
            decoded_bytes: 1,
            fetch_timeout_secs: 5,
            max_new_images: None,
            max_items: 0,
            video_fetch_timeout_secs: 30,
        });
        seed(&info, &cache, "uuid:img", Modality::Image);
        let pins = MmCachePins::new(Some(&cache), None).unwrap();
        let part = img_url(
            format!("data:image/png;base64,{TEST_PNG_BASE64}"),
            Some("img"),
        );
        let raw = info.fetch_raw_media(vec![part], Some(&pins)).await.unwrap();
        cache.clear();
        let result = info
            .prepare_fetched(
                raw,
                ModelDtype::Float16,
                llm_multimodal::VisionPreprocessingContext { token_budget: None },
                Some(&pins),
            )
            .await;
        assert!(result.err().unwrap().to_string().contains("cache reset"));
    }

    #[tokio::test]
    async fn uuid_hit_skips_fetch_and_decode_for_image_audio_and_video() {
        let shm = test_shm_cache();
        let info = muse_spark_info();
        let (img, img_t) = seed(&info, &shm, "uuid:img-1", Modality::Image);
        let (vid, vid_t) = seed(&info, &shm, "video-uuid:vid-1@fps=1", Modality::Video);
        let (aud, aud_t) = seed(&info, &shm, "audio-uuid:aud-1", Modality::Audio);
        let tokens = [1, img_t, 2, vid_t, 3, aud_t, 4];
        let expected = [
            (address_of(&img), Some("uuid:img-1")),
            (address_of(&vid), Some("video-uuid:vid-1@fps=1")),
            (address_of(&aud), Some("audio-uuid:aud-1")),
        ];

        for parts in [
            vec![
                img_url("", Some("img-1")),
                vid_url("", Some("vid-1"), Some(1.0)),
                MediaContentPart::AudioUrl {
                    url: Arc::new(String::new()),
                    uuid: Some("aud-1".into()),
                },
            ],
            vec![
                img_url("https://bad.invalid/i.png", Some("img-1")),
                vid_url("https://bad.invalid/v.mp4", Some("vid-1"), Some(1.0)),
                MediaContentPart::AudioData {
                    data: Vec::new(),
                    mime_type: Some("audio/wav".into()),
                    uuid: Some("aud-1".into()),
                },
            ],
        ] {
            let feats = prepare_with(&info, parts, &tokens, Some(&shm)).await.unwrap();
            let got: Vec<_> = feats
                .iter()
                .map(|f| (address_of(f.data.as_ref().unwrap()), f.mm_hash.as_deref()))
                .collect();
            assert_eq!(got, expected);
        }
    }

    #[tokio::test]
    async fn same_uuid_keeps_video_and_image_tensors_separate() {
        let cache = test_shm_cache();
        let info = qwen3_vl_info();
        let (video, vid_t) = seed(&info, &cache, "video-uuid:shared", Modality::Video);
        let image_ref = || img_url("", Some("shared"));
        let miss = info
            .fetch_raw_media(
                vec![image_ref()],
                MmCachePins::new(Some(&cache), None).as_ref(),
            )
            .await;
        assert!(matches!(miss, Err(crate::Error::MmUuidReference { .. })));
        let (image, img_t) = seed(&info, &cache, "uuid:shared", Modality::Image);
        let features = prepare_with(
            &info,
            vec![image_ref(), vid_url("", Some("shared"), None)],
            &[1, img_t, 2, vid_t, 3],
            Some(&cache),
        )
        .await
        .unwrap();
        assert_eq!(
            address_of(features[0].data.as_ref().unwrap()),
            address_of(&image)
        );
        assert_eq!(
            address_of(features[1].data.as_ref().unwrap()),
            address_of(&video)
        );
    }

    #[tokio::test]
    async fn uuid_only_miss_returns_invalid_request() {
        let shm = test_shm_cache();
        let (qwen, nem) = (qwen3_vl_info(), nemotron_omni_info());
        let (_, img_t) = seed(&qwen, &shm, "uuid:img-hit", Modality::Image);
        let (_, vid_t) = seed(&qwen, &shm, "video-uuid:vid@fps=1", Modality::Video);
        let (_, nem_t) = seed(&nem, &shm, "uuid:nem-img", Modality::Image);

        let check = async |info, parts, tokens: &[u32], cache, expected: &str| {
            let err = prepare_with(info, parts, tokens, cache).await.unwrap_err();
            assert!(err.kind().is_invalid_request());
            assert_eq!(err.to_report_string(), expected);
        };
        // Multi-modality miss (incl. wrong video fps) formats indices like Python.
        let mixed = vec![
            img_url("", Some("img-hit")),
            img_url("", Some("miss")),
            vid_url("", Some("vid"), Some(2.0)),
        ];
        check(
            &qwen,
            mixed,
            &[1, img_t, img_t, vid_t, 2],
            Some(&shm),
            "Cache miss for image at index 1; video at index 0 but data is not provided.",
        )
        .await;
        // Cache disabled rejects even a warm UUID-only ref; Nemotron images bypass SHM.
        let img0 = "Cache miss for image at index 0 but data is not provided.";
        check(
            &qwen,
            vec![img_url("", Some("img-hit"))],
            &[1, img_t, 2],
            None,
            img0,
        )
        .await;
        check(
            &nem,
            vec![img_url("", Some("nem-img"))],
            &[11, nem_t, 12],
            Some(&shm),
            img0,
        )
        .await;
    }

    #[tokio::test]
    async fn content_hits_skip_decode_across_modalities() {
        let (shm, shm_keep) = (test_shm_cache(), test_shm_cache());
        let (qwen, kimi, muse) = (qwen3_vl_info(), kimi_k3_info(), muse_spark_info());
        let img_data = format!("data:image/png;base64,{INVALID_B64}");
        let vid_data = format!("data:video/mp4;base64,{INVALID_B64}");
        let raw = INVALID_BYTES;
        let white =
            hasher::hash_image_with_transparency(raw, None, TransparencyPolicy::CompositeOverWhite);
        let keep = hasher::hash_image_with_transparency(raw, None, TransparencyPolicy::KeepAlpha);
        let aud = hasher::hash_audio(raw);
        let vid = hasher::hash_video_with_sampling(raw, 1.0, None, FrameSampling::EvenRounded);

        let cases = [
            (
                &qwen,
                &shm,
                white,
                Modality::Image,
                img_url(img_data.clone(), None),
            ),
            (
                &kimi,
                &shm_keep,
                keep,
                Modality::Image,
                MediaContentPart::ImageData {
                    data: raw.to_vec(),
                    mime_type: Some("image/png".into()),
                    uuid: None,
                    detail: None,
                },
            ),
            (
                &muse,
                &shm,
                aud,
                Modality::Audio,
                MediaContentPart::AudioData {
                    data: raw.to_vec(),
                    mime_type: Some("audio/wav".into()),
                    uuid: None,
                },
            ),
            (
                &qwen,
                &shm,
                vid,
                Modality::Video,
                vid_url(vid_data, None, Some(1.0)),
            ),
        ];
        for (info, cache, hash, modality, part) in cases {
            let (sent, tok) = seed(info, cache, &format!("content:{hash}"), modality);
            let [feat] = prepare_with(info, vec![part], &[1, tok, 2], Some(cache))
                .await
                .unwrap()
                .try_into()
                .unwrap();
            assert_eq!(address_of(feat.data.as_ref().unwrap()), address_of(&sent));
        }

        // `KeepAlpha` key must miss a `CompositeOverWhite` model and fail decode.
        let err = prepare_with(
            &qwen,
            vec![img_url(img_data, None)],
            &[1, QWEN3_IMAGE_PAD_ID, 2],
            Some(&shm_keep),
        )
        .await
        .unwrap_err();
        assert!(err.kind().is_invalid_request());
    }

    #[test]
    fn empty_input_audio_with_uuid_is_uuid_only_reference() {
        use super::super::{InputAudioFormat, extract_media_parts};
        use crate::request::{ChatContentPart, ChatMessage, ChatRequest};

        let part = |uuid: Option<&str>| ChatContentPart::InputAudio {
            data: String::new(),
            format: Some(InputAudioFormat::Wav),
            uuid: uuid.map(str::to_owned),
        };
        let req = ChatRequest {
            messages: vec![ChatMessage::user(vec![part(Some("aud-uuid")), part(None)])],
            ..ChatRequest::for_test()
        };
        let (parts, _) = extract_media_parts(&req, None).unwrap();
        assert!(
            matches!(&parts[0], MediaContentPart::AudioUrl { url, uuid } if url.is_empty() && uuid.as_deref() == Some("aud-uuid"))
        );
        assert!(
            matches!(&parts[1], MediaContentPart::AudioUrl { url, uuid } if url.as_str() == "data:audio/wav;base64," && uuid.is_none())
        );
    }
}
