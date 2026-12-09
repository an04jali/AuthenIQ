# Scaling AuthenIQ to 10,000 submissions

## Status and design boundary

The current repository implements a synchronous local batch runner, local extractors, Sentence Transformers embeddings, a persistent FAISS flat inner-product index, detector modules, and JSON/Markdown reporting. It does not implement a web API, distributed queues, object storage, a metadata database, managed vector search, or production monitoring. This document proposes a deployment architecture; capacity figures below are planning estimates, not benchmark results.

Verification has covered functional CPU runs on the small synthetic corpus, single-file PDF, DOCX and MP4 CLI smoke runs, and deterministic integration paths. Real Faster-Whisper transcription was verified on `pilot_readout.mp4` with the PyAV/libav fallback; FFmpeg/FFprobe command-line tools were not installed. No throughput, concurrency, memory-capacity, latency-SLO, or 10,000-submission benchmark has been run. The distributed architecture below is proposed and must not be read as implemented or load-tested capability.

## Proposed service layout

```mermaid
flowchart LR
    C[Client / institution] --> A[API gateway + auth]
    A --> M[(Metadata DB)]
    A --> O[(Object storage, encrypted originals)]
    A --> Q[Durable job queue]
    Q --> X[Extraction workers]
    X --> P[(Processed text + source map)]
    X --> Q2[Embedding queue]
    Q2 --> E[GPU/CPU embedding workers]
    E --> V[(Partitioned vector index)]
    E --> Q3[Detection jobs]
    Q3 --> D[Peer / cross-modal / reference workers]
    D --> R[(Report objects)]
    D --> M
    R --> A
```

### API and ingestion

- An authenticated API accepts a batch manifest and presigned object-storage uploads; it validates supported formats, size limits, checksums, tenant ownership, and idempotency keys before enqueueing work.
- Return a batch ID immediately. Provide status polling or a signed callback for completion; keep report downloads access-controlled.
- Use a state machine (`received → validated → extracted → embedded → compared → reported`) and persist each transition so retries resume from the last completed stage.
- Enforce per-tenant rate, storage, and concurrency limits. Stream large uploads rather than buffering whole files in API memory.

### Queue and worker topology

Use a durable broker such as RabbitMQ, SQS, or Kafka selected for the organization's operational environment. Separate queues by workload: validation, PDF/DOCX extraction, video/audio extraction and transcription, embedding, comparison, and report generation. Include tenant ID, document ID, content hash, attempt count, deadline, and trace ID in each message; keep large payloads in object storage.

Workers should be independently horizontally scalable:

- CPU workers for file validation, PDF/DOCX extraction, normalization, boilerplate, and report formatting.
- CPU or GPU workers for Sentence Transformer embedding; batch compatible chunks to amortize tokenizer and model overhead.
- Separate transcription workers with Faster-Whisper and FFmpeg/PyAV. Use GPU pools only when utilization and latency measurements justify them.
- Detection workers partitioned by tenant/corpus shard; avoid rebuilding the full corpus index per request.

At 10,000 submissions, an intake scheduler should apply backpressure based on queue age, GPU/CPU saturation, and video-duration cost. A video-heavy batch should not starve short text-only submissions.

### Storage and metadata

- **Object storage:** original uploads, extracted intermediate payloads, and generated reports. Enable server-side encryption, versioning, lifecycle expiration, and tenant-scoped access policies. Record cryptographic checksums and immutable provenance metadata.
- **Metadata database:** PostgreSQL or equivalent for tenants, submissions, document versions, chunk metadata, job states, detector versions, consent/retention policies, and report locations. Use uniqueness constraints on `(tenant_id, document_id, version)` and idempotency keys.
- **Processed text/source map:** store chunk text and source metadata (page, paragraph, start/end timestamp) separately from vector rows. Each chunk must retain a stable ID and extractor/model version.
- **Reports:** immutable per-run objects, with a database pointer and retention policy; do not overwrite a prior assessment when the same file is resubmitted.

### Vector index and retrieval

The implemented FAISS `IndexFlatIP` provides exact inner-product search for normalized vectors and is useful for small-to-medium local corpora. A 10,000-submission corpus may contain substantially more than 10,000 vectors because each document yields multiple overlapping chunks; index size and query cost depend on average chunk count and embedding dimension.

Proposed stages:

1. Partition vectors by tenant/corpus, model version, and optionally language or submission cohort. Keep peer submissions and approved external references logically distinct.
2. Begin with FAISS flat shards if measured query latency and memory are acceptable. At larger vector counts, benchmark IVF/HNSW or a managed/self-hosted vector service; select by recall/latency/memory tests rather than assumption.
3. Maintain a shard catalog that maps tenant and corpus version to index generation. Build a new immutable generation, validate vector/metadata counts, then atomically swap the active pointer.
4. Search relevant shards in parallel, merge top-k candidates, apply document/file-type filters, and re-rank candidates with exact text checks or a second-stage cross-encoder only if benchmarks justify it.
5. Keep index version, embedding model revision, normalization version, dimensions, and chunker configuration in metadata. A model change requires a new embedding generation, not mixed vectors.

### Deduplication and caching

- Hash raw files for exact upload idempotency and deduplication within a tenant. A same-content upload under a different tenant must remain isolated unless policy explicitly permits shared storage.
- Cache extracted text by `(content_hash, extractor_version, config_hash)` and embeddings by `(normalized_chunk_hash, model_revision, preprocessing_version)`.
- Deduplicate repeated chunks within a document and, where privacy/tenant policy allows, within one tenant corpus. Keep a reference count/provenance table so deleting a document does not delete vectors still referenced by another authorized submission.
- Cache loaded model instances per worker process; cap concurrent model copies to avoid CPU/RAM/GPU exhaustion.
- Do not share cross-tenant embedding caches unless privacy, data residency, and side-channel review explicitly approve it.

### Security, privacy, and governance

- TLS for transport; encryption at rest with managed key rotation. Keep keys and credentials outside YAML and source control.
- Strong tenant isolation in the API, database queries, object paths, caches, queues, and vector shards. Apply least privilege to workers and signed object URLs.
- Malware scanning, decompression/zip-bomb limits for DOCX, maximum PDF page count, MP4 duration/size caps, and sandboxed native-media processing.
- Define retention/deletion behavior for originals, transcripts, embeddings, indexes, caches, and reports. A deletion request must remove or tombstone each derived artifact and rebuild affected immutable index generations.
- Audit access to source passages and report downloads. Avoid logging full submitted text; redact identifiers and secrets from application logs.
- Publish clear reviewer guidance: match scores are candidates; AI-content indicators are not proof of authorship; human adjudication is required.
- Obtain appropriate consent and legal review before processing student content, storing derived embeddings, or using data for calibration.

### Monitoring and failure recovery

Instrument request/job counts, queue depth and age, extraction failure rate by type, transcription throughput and real-time factor, chunks per document, embedding batch latency, index search latency, report time, memory/VRAM, retries, and dead-letter volume. Add structured logs and distributed traces keyed by batch/document/trace IDs, without raw passage content.

Use bounded retries with jitter for transient infrastructure errors; do not retry deterministic corruption failures. Route repeated failures to a dead-letter queue with a reprocess action. Workers should be idempotent and commit outputs through temporary objects or immutable generations. Add heartbeat/lease expiry for crashed jobs and reconciliation that detects metadata/vector-count mismatch. Keep backups of metadata and active index manifests and regularly test restore.

### Likely bottlenecks and sizing plan

The likely bottlenecks are video decode/transcription CPU time, model loading and GPU memory, embedding throughput, index fan-out, PDF/DOCX pathological inputs, and aggregate reporting for very large batches. The current project has no 10,000-document benchmark, so no throughput or instance count is asserted.

Before production sizing, benchmark representative anonymized files and workloads at 100, 1,000, and 10,000 submissions. Measure p50/p95 end-to-end and per-stage latency, chunks per submission, vector storage per chunk, index recall@k, CPU/GPU utilization, memory peak, and retry rate. Include text-heavy, long-PDF, short-MP4, long-MP4, corrupted, and concurrent-tenant cases. Set service-level objectives only after those measurements.

### Migration path

1. Keep the current synchronous local runner for reproducible small batches and reference validation.
2. Extract the orchestration stages into idempotent job handlers with explicit inputs/outputs and persisted status.
3. Move originals, extracted payloads, and reports to object storage; add the metadata database and durable queue.
4. Run local FAISS as partitioned immutable shards behind a retrieval interface; benchmark alternatives against labeled relevance data.
5. Add tenant isolation, retention/deletion, monitoring, failover and load testing before exposing a multi-tenant API.

This sequence preserves the current Python detector interfaces while making infrastructure migration measurable and reversible.
