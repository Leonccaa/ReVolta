// SPDX-License-Identifier: Apache-2.0
//! Byte-bounded processor history. The engine receives ordinary inline items
//! or upstream SHM handles, never an implicit reference to the LRU.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use super::{MmCacheItem, MmProcessorCache};
use crate::MmFeatures;

type Pins = vllm_mm_cache::MmCachePins<MmCacheItem>;

struct Entry {
    bytes: usize,
    item: MmCacheItem,
    // A handle remains valid through eviction until the last request releases it.
    pins: Option<Pins>,
}

#[derive(Default)]
pub(crate) struct State {
    pub(crate) metrics: Option<vllm_metrics::MmCacheHandles>,
    capacity: usize,
    used: usize,
    tick: u64,
    generation: u64,
    entries: HashMap<String, (u64, Arc<Entry>)>,
    order: BTreeMap<u64, String>,
}

pub(crate) type Lru = Arc<Mutex<State>>;

pub(crate) fn history(capacity: usize) -> Lru {
    Arc::new(Mutex::new(State {
        capacity,
        ..State::default()
    }))
}

impl State {
    fn insert(&mut self, key: &str, entry: &Arc<Entry>) {
        if entry.bytes > self.capacity {
            return;
        }
        if let Some((tick, old)) = self.entries.remove(key) {
            self.order.remove(&tick);
            self.used -= old.bytes;
        }
        while entry.bytes > self.capacity - self.used {
            let (_, victim) = self.order.pop_first().unwrap();
            self.used -= self.entries.remove(&victim).unwrap().1.bytes;
        }
        self.tick += 1;
        self.used += entry.bytes;
        self.order.insert(self.tick, key.to_owned());
        self.entries.insert(key.to_owned(), (self.tick, entry.clone()));
    }
}

struct Held {
    entry: Arc<Entry>,
    hit: bool,
}

/// Pin all items needed by a request until it has submitted all samples.
pub struct MmCachePins {
    cache: Option<Arc<MmProcessorCache>>,
    pins: Option<Pins>,
    lru: Option<Lru>,
    generation: u64,
    held: Mutex<HashMap<String, Held>>,
}

impl MmCachePins {
    pub(crate) fn new(cache: Option<&Arc<MmProcessorCache>>, lru: Option<Lru>) -> Option<Self> {
        if cache.is_none() && lru.is_none() {
            return None;
        }
        let generation = lru.as_ref().map_or(0, |l| l.lock().unwrap().generation);
        Some(Self {
            cache: cache.cloned(),
            pins: cache.map(|c| c.pins()),
            generation,
            lru,
            held: Default::default(),
        })
    }

    pub(crate) fn clear(&self) {
        let mut state = self.lru.as_ref().map(|l| l.lock().unwrap());
        if let Some(c) = state.as_deref_mut() {
            *c = State {
                metrics: c.metrics.take(),
                capacity: c.capacity,
                generation: c.generation + 1,
                ..Default::default()
            };
            // The LRU owns the keys. Unlink each transport handle only
            // after all requests that already resolved it are done.
            if let Some(cache) = &self.cache {
                cache.reset_metrics();
            } else if let Some(metrics) = &c.metrics {
                metrics.reset_recent();
            }
        } else if let Some(cache) = &self.cache {
            cache.clear();
        }
    }

    pub(crate) fn publish(&self, features: Option<&mut MmFeatures>) {
        let Some(lru) = &self.lru else { return };
        let mut held = self.held.lock().unwrap();
        let mut c = lru.lock().unwrap();
        if c.generation != self.generation {
            return;
        }
        // Match Python's hit-first order without changing prompt positions.
        // If another request replaced a key, this request can finish
        // with its own pinned item but must not roll back the cache.
        let mut keys: Vec<_> = held
            .iter()
            .filter(|(key, item)| match c.entries.get(*key) {
                Some((_, current)) => Arc::ptr_eq(current, &item.entry),
                None => !item.hit,
            })
            .map(|(key, _)| key.clone())
            .collect();
        keys.sort_by(|a, b| {
            fn identity(key: &str) -> &str {
                key.strip_prefix("uuid:")
                    .or_else(|| key.strip_prefix("video-uuid:"))
                    .or_else(|| key.strip_prefix("content:"))
                    .unwrap_or(key)
            }
            (!c.entries.contains_key(a), identity(a), a).cmp(&(
                !c.entries.contains_key(b),
                identity(b),
                b,
            ))
        });
        for key in &keys {
            c.insert(key, &held[key].entry);
        }
        let (Some(cache), Some(features)) = (&self.cache, features) else {
            return;
        };
        // Keep the physical order close to eviction order. Group duplicate
        // content only. A cold batch can reuse a UUID for different payloads.
        let mut positions: HashMap<String, Vec<usize>> = HashMap::new();
        for (i, f) in features.iter().enumerate() {
            positions
                .entry(f.mm_hash.as_ref().unwrap_or(&f.identifier).clone())
                .or_default()
                .push(i);
        }
        for key in keys {
            let Some(index) = positions.get(&key) else {
                continue;
            };
            if index.len() > 1 && !key.starts_with("content:") {
                continue;
            }
            let Some((_, entry)) = c.entries.get_mut(&key) else {
                continue;
            };
            if entry.pins.is_some() {
                continue;
            }
            let pins = cache.transport_pins();
            let item = pins.put_or_inline(&key, entry.item.clone());
            if item.data.contains_key("address") {
                for &i in index {
                    features[i].data = Some(item.data.clone());
                }
                *entry = Arc::new(Entry {
                    bytes: entry.bytes,
                    item,
                    pins: Some(pins),
                });
                held.get_mut(&key).unwrap().entry = entry.clone();
            }
        }
    }

    pub fn is_cached(&self, key: &str) -> bool {
        let Some(lru) = &self.lru else {
            return self.pins.as_ref().unwrap().is_cached(key);
        };
        let held = self.held.lock().unwrap();
        let c = lru.lock().unwrap();
        if let Some(item) = held.get(key) {
            return item.entry.bytes <= c.capacity;
        }
        c.generation == self.generation && c.entries.contains_key(key)
    }

    pub fn get_cached(&self, key: &str) -> Option<MmCacheItem> {
        let Some(lru) = &self.lru else {
            return self.pins.as_ref().unwrap().get_cached(key);
        };
        let mut held = self.held.lock().unwrap();
        // A reset prevents new lookups and publication. Already resolved
        // media stays valid while this request fetches the rest of its input.
        if let Some(e) = held.get(key) {
            return Some(e.entry.item.clone());
        }
        let c = lru.lock().unwrap();
        if c.generation != self.generation {
            return None;
        }
        let entry = c.entries.get(key)?.1.clone();
        let item = entry.item.clone();
        held.insert(key.into(), Held { entry, hit: true });
        Some(item)
    }

    pub fn put_or_inline(&self, key: &str, item: MmCacheItem) -> MmCacheItem {
        if self.lru.is_none() {
            return self.pins.as_ref().unwrap().put_or_inline(key, item);
        }
        let bytes = super::models::history_bytes(&item.data);
        self.held.lock().unwrap().entry(key.into()).or_insert_with(|| Held {
            hit: false,
            entry: Arc::new(Entry {
                bytes,
                item: item.clone(),
                pins: None,
            }),
        });
        item
    }

    pub fn record_lookups(&self, n: usize, h: usize) {
        if let Some(pins) = &self.pins {
            pins.record_lookups(n, h)
        } else if let Some(lru) = &self.lru
            && let Some(metrics) = &lru.lock().unwrap().metrics
        {
            metrics.record(n as u64, h as u64);
        }
    }
}
