# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Active Host KV for block-addressed attention.

The scheduler uses budget and planning without importing device code. Workers
bind one history store to the planned layers before graph capture. The store
caches selected rows on device while HostPageTable owns the backing pages.
"""
