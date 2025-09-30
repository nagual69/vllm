# EpiCache KV cache integration guide

This document captures the current understanding of the EpiCache paper and aligns it with vLLM’s implementation so we can scope, prototype, and upstream episodic KV cache management safely.

## EpiCache in a nutshell

- **Block-wise prefill with bounded memory** – prompts are streamed in fixed blocks, any overflow above the budget $M$ is pruned immediately, keeping peak usage close to $M + M_{\text{block}}$ (paper reports up to 3.5× lower peaks).
- **Episodic clustering & medoid prompts** – multi-turn histories are embedded (Qwen3-0.6B in the paper), clustered per topic, and each episode contributes a medoid span that can be patched back into the prompt when similar queries arrive (up to 40% accuracy gains at 4–6× compression on LongConvQA).
- **Sensitivity-weighted layer budgets** – per-layer KV sensitivities are profiled once, then cache slots are redistributed with softmax weights ($\alpha \approx 1.1$–1.3) to preserve high-impact layers (KL divergence drops by ~0.8 vs a uniform policy).
- **Runtime observations** – episodic lookup adds <5% latency per turn and decoding can speed up 2.4× due to smaller active KV tables.
- **Assumptions in the paper** – fixed number of episodes, offline clustering, no KV quantization, and no adaptive medoid count (flagged as future work).

## vLLM KV cache architecture (as of `feature/epicache-orchestration`)

### Request lifecycle

1. `EngineCore` (`vllm/v1/engine/core.py`) owns initialization, builds the KV cache configs, and hands a `Scheduler` + `request_block_hasher` down to workers.
2. `Scheduler` (`vllm/v1/core/sched/scheduler.py`) manages waiting/running queues, chunked prefill budgeting, and invokes `KVCacheManager.allocate_slots` for every scheduled batch.
3. Workers (`vllm/v1/worker/gpu_model_runner.py`, TPU variants) consume scheduler output, bind tensors, and call the CUDA kernels (`csrc/attention/paged_attention_v2.cu`) through `_custom_ops`.
4. Prefix hits, evictions, and offloading events are surfaced back to the scheduler via `KVCacheManager` and (optionally) `kv_events` / `kv_offload`.

### Core components to touch

- **`KVCacheManager` (`vllm/v1/core/kv_cache_manager.py`)** – orchestrates block allocation/free, cache commit, and exposes `KVCacheBlocks` to the scheduler.
- **`KVCacheCoordinator` + `SingleTypeKVCacheManager` (`vllm/v1/core/kv_cache_coordinator.py`, `single_type_kv_cache_manager.py`)** – keep separate block tables per KV cache group (full attention, sliding window, cross-attention, etc.) and implement `find_longest_cache_hit`.
- **`BlockPool` (`vllm/v1/core/block_pool.py`)** – owns the free list (`FreeKVCacheBlockQueue`), handles hash lookups via `BlockHashToBlockMap`, and emits `KVCacheEvent`s.
- **`Request` (`vllm/v1/request.py`)** – tracks prompt/output tokens, block hashes, medoid-compatible metadata; the hasher is wired up in `EngineCore` via `get_request_block_hasher` (`kv_cache_utils.py`).
- **`kv_offload` (`vllm/v1/kv_offload/`)** – optional CPU/NVMe spill path using `LRUOffloadingManager`; worth reusing for episodic persistence.
- **`SchedulerConfig` toggles** – `chunked_prefill_enabled`, `long_prefill_token_threshold`, and decode-context parallelism (`dcp_world_size`) all impact block arithmetic and need to remain valid when EpiCache introduces staged eviction.

### Existing hooks and constraints

- Prefix caching already relies on block hashes and `block_pool.touch`; EpiCache’s medoid reuse can piggyback on this plumbing if we expose mutable “read-only” block references.
- `chunked_prefill` runs today without custom eviction; EpiCache’s bounded-prefill needs an adjustable policy inside `KVCacheManager.allocate_slots` or `SingleTypeKVCacheManager.save_new_computed_blocks`.
- `BlockPool` assumes uniform block size across groups; EpiCache should keep that assumption or extend `kv_cache_config` in step with the CUDA kernels.
- Offloading currently does not batch related blocks; a new episodic manager should exploit `LRUOffloadingManager.prepare_store` to keep medoid spans contiguous.
- Contribution guidance (see `docs/contributing/README.md`) requires feature flags, documentation, unit tests, and DCO-signed commits.

## Mapping EpiCache features to vLLM

| EpiCache idea | vLLM surface | Notes |
| --- | --- | --- |
| Block-wise bounded prefill | `Scheduler.schedule` + `KVCacheManager.allocate_slots` | Add a per-request budget and reclaim overflow blocks immediately. |
| Episodic clustering + medoids | New module in `vllm/v1/core/episodic_store.py` + request metadata | Store block IDs + block hashes outside the hot path, fetch candidates before prefill, and patch the prompt via prefix caching logic. |
| Sensitivity-aware layer budgets | `BlockPool.cache_full_blocks`, `SingleTypeKVCacheManager.cache_blocks` | Weight eviction order per layer / head using profiled sensitivities. |
| Episodic persistence | `kv_offload` backends | Extend `LRUOffloadingManager` with episodic awareness so medoid blocks spill and restore together. |
| Runtime telemetry | `PrefixCacheStats`, scheduler metrics | Add counters for episodic hit rate, medoid reuse, and sensitivity overrides. |

## Implementation roadmap

### Phase 0 – Baseline + scaffolding

1. Branch from upstream vLLM (`feature/epicache-orchestration` already created here).
2. Record baseline metrics:

	 ```bash
	 python benchmarks/benchmark_prefix_caching.py \
		 --model meta-llama/Llama-3-8B-Instruct --max-num-prompts 64
	 python benchmarks/benchmark_serving.py --model meta-llama/Llama-3-8B-Instruct
	 ```

3. Enable KV stats via `--kv-cache-statistics` (updates `PrefixCacheStats`) and capture GPU memory traces (e.g., `torch.cuda.memory_summary()` in a throwaway branch).

### Phase 1 – Episodic metadata plane

- Create `vllm/v1/core/episodic_store.py` with:
	- CPU-hosted medoid tensors (torch or faiss) and metadata about block IDs, block hashes, layer sensitivities.
	- APIs: `register_episode()`, `sample_candidates(prompt_embedding)`, `touch_episode()`, `evict_episode()`.
	- Optional persistence: reuse `kv_offload.backend.Backend` to spill feature vectors alongside block hashes.
- Thread `episode_id` through `Request` (likely via `sampling_params.extra_args`).

### Phase 2 – Bounded block prefill

- Introduce a per-request `kv_budget_tokens` (default `cache_config.block_size * budget_blocks`).
- In `KVCacheManager.allocate_slots`:
	- After `save_new_computed_blocks`, reclaim oldest blocks if `num_tokens_need_slot` exceeds the EpiCache budget.
	- Emit metrics (`PrefixCacheStats` or a new `EpisodicCacheStats`).
- Ensure `Scheduler` still honours `max_model_len` / `max_num_batched_tokens` invariants.

### Phase 3 – Episodic prompt patching

- Extend `SingleTypeKVCacheManager.find_longest_cache_hit` (full attention path first) so it:
	1. Asks `episodic_store` for candidate medoid blocks based on the incoming request embedding / intent ID.
	2. Treats accepted episodes as “pre-computed blocks” by returning them in the hit list and marking them as read-only in `BlockPool.touch`.
- Add a guardrail so patched blocks do not exceed the configured budget (drop lowest-similarity medoids first).
- Update worker metadata builders (`AttentionGroup.metadata_builders`) to flag read-only blocks when building the block tables.

### Phase 4 – Sensitivity-aware eviction

- Load a sensitivity profile (CSV or JSON) at engine start; stash in `EngineCore` and hand to the scheduler.
- Modify `BlockPool.cache_full_blocks` and `free_blocks` to maintain two queues: high-priority (sensitive layers) and low-priority.
- When eviction is required, pop from low-priority first, but never evict a block referenced by an active episode.
- Add CLI / config entries (`--episodic-sensitivity-table`, fallback to uniform weights).

### Phase 5 – Offload + scheduler glue

- Implement `EpisodicAwareLRUManager` (wraps `LRUOffloadingManager`) to group block hashes by `episode_id` for load/store.
- In `Scheduler.schedule`, propagate `episode_id` + `episode_state` so downstream components know whether to reuse or refresh medoids.
- Emit telemetry via `metrics_logger` (e.g., `episodic_hits`, `episodic_spills`, `sensitivity_evictions`).

### Phase 6 – Testing & docs

- **Unit tests**
	- `tests/v1/core/test_episodic_store.py` – CRUD + eviction ordering.
	- `tests/v1/core/test_kv_cache_manager_epicache.py` – bounded prefill, read-only blocks, sensitivity ordering.
- **Integration tests**
	- Add `tests/v1/runtime/test_episodic_prefill.py` to simulate multi-turn dialog across episodes.
	- Extend `tests/v1/tpu/test_kv_cache_update_kernel.py` with an episodic flag if TPU is supported.
- **Benchmarks**
	- Create `benchmarks/episodic/benchmark_epicache.py` mirroring the LongConvQA setting from the paper.
- **Docs**
	- Update `docs/serving/kv_cache.md` and `docs/features/paged_attention.md` with the new feature flag and tuning advice.

### Phase 7 – Upstream readiness

- Feature flag all behaviour under `--enable-episodic-cache` (default off).
- Document configuration, metrics, and troubleshooting in this guide plus release notes (`RELEASE.md`).
- Ensure PR checklist covers: unit tests (`pytest -k episodic`), linters (`pre-commit run -a`), and targeted benchmarks.
- Follow contribution etiquette (signed commits, prefixed PR title, architecture summary).

## Quality gates & verification

- **Build** – `uv pip install -e .` (CUDA build if kernels changed). Re-run if `csrc` is touched; use `tools/pre_commit/check_spdx_header.py` for SPDX compliance.
- **Lint** – `pre-commit run -a` (Python, CUDA formatting, markdownlint).
- **Unit tests** – `pytest tests/v1/core/test_episodic_store.py tests/v1/core/test_kv_cache_manager_epicache.py`.
- **Runtime smoke** – `python -m vllm.entrypoints.openai.api_server --model <model> --enable-episodic-cache` and fire a short chat session.
- **Benchmarks** – rerun the Phase 0 scripts plus the new episodic benchmark; compare GPU memory and latency deltas.

## Follow-ups & open questions

- Adaptive episode counts and online clustering (paper future work) – consider incremental k-means or density-based updates once the static path is stable.
- Episodic KV quantization – evaluate compatibility with existing `vllm/model_executor/layers/quantization/kv_cache.py` helpers.
- Multi-tenant interactions – confirm episodic budgets play well with pool-based load balancing and LoRA adapters.
- Upstream discussion – schedule a design review with vLLM maintainers once prototype metrics look healthy.
