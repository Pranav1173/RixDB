# `RixDB` — C++ Native Vector Database · Architecture Blueprint
### High-Performance · Zero-Dependency · Python-Embeddable · SIMD-Accelerated

> **Source of truth** for the implementation of a standalone, publishable C++ vector database
> with Python bindings. Designed as a standalone, high-performance, embeddable vector database.
> Fully usable by any project that needs fast local ANN search.
>
> No standalone code snippets. Short illustrative lines may appear inside architecture diagrams to clarify API shape — these are design sketches, not executable examples.

---

## Table of Contents

1. [Problem Statement & Non-Goals](#1-problem-statement--non-goals)
2. [Vision & Design Philosophy](#2-vision--design-philosophy)
3. [Full System Architecture](#3-full-system-architecture)
4. [Component Map & Responsibilities](#4-component-map--responsibilities)
5. [The HNSW Algorithm — Theory & Design Decisions](#5-the-hnsw-algorithm--theory--design-decisions)
6. [Distance Computation & SIMD Kernel](#6-distance-computation--simd-kernel)
7. [Memory Layout & Data Structures](#7-memory-layout--data-structures)
8. [Persistence & Memory-Mapped I/O](#8-persistence--memory-mapped-io)
9. [Metadata Store](#9-metadata-store)
10. [Incremental Update Engine](#10-incremental-update-engine)
11. [Thread Safety & Concurrency Model](#11-thread-safety--concurrency-model)
12. [Python Binding Layer (pybind11)](#12-python-binding-layer-pybind11)
13. [Public API Design](#13-public-api-design)
14. [Configuration & Tuning Parameters](#14-configuration--tuning-parameters)
15. [Error Handling & Safety Model](#15-error-handling--safety-model)
16. [Benchmarking Strategy](#16-benchmarking-strategy)
17. [Testing Strategy](#17-testing-strategy)
18. [Build System & Cross-Platform Strategy](#18-build-system--cross-platform-strategy)
19. [Packaging & Distribution](#19-packaging--distribution)
20. [Project Structure](#20-project-structure)
21. [Technology Stack](#21-technology-stack)
22. [Development Phases & Roadmap](#22-development-phases--roadmap)
23. [Constraints, Trade-offs & Known Limits](#23-constraints-trade-offs--known-limits)
24. [Appendix: Key References & Quick Reference](#24-appendix-key-references--quick-reference)

---

## 1. Problem Statement & Non-Goals

### Problem

Existing vector database solutions for local Python applications have a clear gap:

| Solution | Problem |
|---|---|
| ChromaDB | Python overhead, heavy transitive deps, 200–500ms startup, slow on 100K+ vectors |
| FAISS | No metadata, manual serialization, no incremental updates, complex API |
| Qdrant (embedded) | Large binary, overkill for single-process use, Rust dependency |
| Annoy | Read-only after build, no metadata, no incremental updates |
| Pure Python ANN | 10–100× slower than native, GIL limits parallelism |
| hnswlib | Close, but general-purpose API, no metadata store, no incremental deletes |

What is needed is a library that:

- Has **zero runtime dependencies** — ships as a single compiled `.so` / `.pyd`
- Loads an index in **under 100ms** regardless of size via memory mapping (target)
- Performs ANN queries in **under 20ms** on indices up to 100K vectors and **under 50ms** up to 500K vectors (target)
- Supports **incremental updates** — insert and delete without full rebuilds
- Carries **rich metadata** per vector — filepath, line ranges, symbol names, content hashes
- Exposes a **clean Python API** via pybind11 that feels native to Python developers
- Builds and ships **pre-compiled wheels** for all major platforms via CI

### Non-Goals

This is not a distributed database. It does not support multi-process concurrent writes. It does not support network clients or a REST API. It is not a general-purpose key-value store. It does not perform its own embedding — it accepts pre-computed float32 vectors. It does not manage the embedding model. It does not replace PostgreSQL, SQLite, or any relational database.

---

## 2. Vision & Design Philosophy

### What RixDB Is

A focused, embeddable, zero-dependency C++ library that does one thing extremely well: store a collection of float32 vectors with associated metadata, build an HNSW index over them, and answer approximate nearest neighbor queries as fast as the hardware allows.

It is designed to be the retrieval engine inside any local Python application. The API is general-purpose: document search, image similarity, code search, recommendation systems at local scale — any use case that needs fast local ANN search.

### Core Design Principles

| Principle | What It Means |
|---|---|
| **Correct before fast** | Scalar implementation first, fully tested, then SIMD optimization layered on top |
| **Zero runtime deps** | The compiled extension imports with no shared library requirements beyond libc/libc++ |
| **mmap-first** | Index lives on disk, mapped into memory — OS page cache manages RAM, cold loads under 100ms (target) |
| **Incremental by design** | Insert and delete are first-class operations, not afterthoughts |
| **Metadata-native** | Every vector carries structured metadata — not a separate lookup table |
| **Python-first API** | pybind11 bindings designed to feel idiomatic from the Python side |
| **Benchmark-driven** | No performance claim without a reproducible benchmark proving it |
| **Single-writer, many-reader** | Concurrency model kept simple and safe: one writer at a time, reads always safe |

### Design Targets

These are conservative engineering targets, not measured results. RixDB is a first-principles implementation — these numbers reflect what a correct HNSW implementation with AVX2 SIMD and mmap persistence should be able to achieve. Verified benchmarks will replace these once Phase B is complete.

Query latency under 20ms at 100K vectors on a mid-range developer laptop (conservative — hnswlib achieves ~4ms; matching that on a first implementation is not expected). Cold load time under 100ms for any index size (mmap makes this highly achievable). Recall@10 above 0.95 at default settings (this is algorithm-determined, not implementation-determined — achievable at any quality level). Incremental insert and delete without full index rebuild. Pre-built wheels available on PyPI for Linux x86_64, Linux aarch64, macOS x86_64, macOS arm64, and Windows x86_64.

---

## 3. Full System Architecture

> **Naming convention:** The PyPI distribution name is `rixdb`
> (`pip install rixdb`). The Python module name is `rix` (`import rix`).
> This is intentional — short import names reduce friction in daily use.
> The diagram below uses `import rix` throughout.

```
╔════════════════════════════════════════════════════════════════════════════════════╗
║                            RIXDB LIBRARY BOUNDARY                                  ║
║                                                                                    ║
║  ┌──────────────────────────────────────────────────────────────────────────────┐  ║
║  │                        PYTHON CONSUMER                                       │  ║
║  │                                                                              │  ║
║  │   import rix                                                                 │  ║
║  │   db = rix.Index.open_or_create(dim=768, metric="cosine", path="./my_index") │  ║
║  │   db.upsert(ids, vectors, metadata)                                          │  ║
║  │   results = db.search(query_vector, top_k=8)                                 │  ║
║  └──────────────────────────────────┬───────────────────────────────────────────┘  ║
║                                     │  Python objects (numpy arrays, dicts)        ║
║                                     ▼                                              ║
║  ┌─────────────────────────────────────────────────────────────────────────┐       ║
║  │                     PYBIND11 BINDING LAYER                              │       ║
║  │                                                                         │       ║
║  │   bindings.cpp                                                          │       ║
║  │   • numpy array → raw float32* pointer (zero-copy where possible)       │       ║
║  │   • Python dict → MetadataRecord C++ struct                             │       ║
║  │   • C++ exceptions → Python exceptions with clean messages              │       ║
║  │   • GIL release during long operations (indexing, batch search)         │       ║
║  └──────────────────────────────────┬──────────────────────────────────────┘       ║
║                                     │  raw C++ types                               ║
║                                     ▼                                              ║
║  ┌─────────────────────────────────────────────────────────────────────────┐       ║
║  │                          CORE ENGINE                                    │       ║
║  │                                                                         │       ║
║  │  ┌──────────────────────┐    ┌──────────────────────────────────────┐   │       ║
║  │  │   HNSW INDEX         │    │   SIMD DISTANCE KERNEL               │   │       ║
║  │  │                      │    │                                      │   │       ║
║  │  │  Graph construction  │    │  Runtime CPU feature detection       │   │       ║
║  │  │  Greedy search       │◄───│  AVX-512 / AVX2 / SSE4.2 / NEON      │   │       ║
║  │  │  Layer management    │    │  Scalar fallback                     │   │       ║
║  │  │  Entry point mgmt    │    │  Cosine + L2 + inner product         │   │       ║
║  │  └──────────────────────┘    └──────────────────────────────────────┘   │       ║
║  │                                                                         │       ║
║  │  ┌──────────────────────┐    ┌──────────────────────────────────────┐   │       ║
║  │  │  VECTOR STORE        │    │  METADATA STORE                      │   │       ║
║  │  │                      │    │                                      │   │       ║
║  │  │  Flat contiguous     │    │  Fixed-width binary records          │   │       ║
║  │  │  float32 array       │    │  String pool with offsets            │   │       ║
║  │  │  mmap'd from disk    │    │  O(1) lookup by internal ID          │   │       ║
║  │  │  Cache-line aligned  │    │  mmap'd from disk                    │   │       ║
║  │  └──────────────────────┘    └──────────────────────────────────────┘   │       ║
║  │                                                                         │       ║
║  │  ┌──────────────────────┐    ┌──────────────────────────────────────┐   │       ║
║  │  │  INCREMENTAL UPDATE  │    │  CONCURRENCY MANAGER                 │   │       ║
║  │  │  ENGINE              │    │                                      │   │       ║
║  │  │                      │    │  Single-writer lock                  │   │       ║
║  │  │  Insert pipeline     │    │  Lock-free reads via versioned ptr   │   │       ║
║  │  │  Tombstone deletes   │    │  GIL release for batch ops           │   │       ║
║  │  │  Compaction trigger  │    │  Thread pool for parallel indexing   │   │       ║
║  │  └──────────────────────┘    └──────────────────────────────────────┘   │       ║
║  └─────────────────────────────────────────────────────────────────────────┘       ║
║                                     │                                              ║
║                                     ▼                                              ║
║  ┌─────────────────────────────────────────────────────────────────────────┐       ║
║  │                      PERSISTENCE LAYER                                  │       ║
║  │                                                                         │       ║
║  │   index.hnsw     HNSW graph structure + raw float32 vectors             │       ║
║  │   index.meta     Metadata records + string pool                         │       ║
║  │   index.tombstone  Deleted IDs awaiting compaction                      │       ║
║  │   index.manifest   Version, dimensions, metric, record counts           │       ║
║  │                                                                         │       ║
║  │   All files memory-mapped. Atomic saves via .tmp + rename.              │       ║
║  └─────────────────────────────────────────────────────────────────────────┘       ║
╚════════════════════════════════════════════════════════════════════════════════════╝
```

### Data Flow: Insert

```
┌──────────────────────────────────────────────────────────────────────────┐
│  INSERT FLOW                                                             │
│                                                                          │
│  Python: db.upsert(ids[], vectors[], metadata[])                         │
│       │                                                                  │
│       ▼                                                                  │
│  pybind11: numpy float32 array → raw float32* (zero-copy buffer proto)   │
│            Python dicts → MetadataRecord structs                         │
│       │                                                                  │
│       ▼                                                                  │
│  GIL released for the duration of the C++ operation                      │
│       │                                                                  │
│       ▼                                                                  │
│  For each (id, vector, metadata):                                        │
│    1. Check if id already exists → if yes, delete old entry (tombstone)  │
│    2. L2-normalize vector if metric is cosine                            │
│    3. Assign internal integer ID (append-only counter)                   │
│    4. Append vector to flat float32 store (cache-line aligned)           │
│    5. Write metadata record to metadata store                            │
│    6. Assign HNSW layer via random level generation                      │
│    7. Insert node into HNSW graph:                                       │
│       a. Greedy search from entry point to find ef_construction          │
│          nearest neighbors at each layer                                 │
│       b. Select M best neighbors using heuristic                         │
│       c. Write bidirectional edges                                       │
│       d. Shrink neighbor lists if they exceed M_max                      │
│    8. Update entry point if new node is highest layer                    │
│       │                                                                  │
│  Acquire write lock only during graph edge writes (minimized hold time)  │
│       │                                                                  │
│  Write-back to mmap'd files (OS handles flush timing)                    │
│  Optionally call msync for durability guarantee                          │
└──────────────────────────────────────────────────────────────────────────┘
```

### Data Flow: Query

```
┌──────────────────────────────────────────────────────────────────────────┐
│  QUERY FLOW                                                              │
│                                                                          │
│  Python: results = db.search(query_vector, top_k=8, filters={})          │
│       │                                                                  │
│       ▼                                                                  │
│  pybind11: numpy array → raw float32* (zero-copy)                        │
│       │                                                                  │
│       ▼                                                                  │
│  GIL released                                                            │
│       │                                                                  │
│       ▼                                                                  │
│  L2-normalize query vector (if cosine metric)                            │
│       │                                                                  │
│       ▼                                                                  │
│  HNSW greedy search:                                                     │
│    Start at entry point node (highest layer)                             │
│    For each layer from top to layer 1:                                   │
│      Greedy descent: follow edges to closer neighbors                    │
│      SIMD dot-product used for every distance computation                │
│    At layer 0:                                                           │
│      Expand search with ef_search=50 candidates                          │
│      Maintain max-heap of size ef_search                                 │
│      SIMD batch distance computation over candidate set                  │
│       │                                                                  │
│       ▼                                                                  │
│  Extract top_k results from heap                                         │
│       │                                                                  │
│       ▼                                                                  │
│  Filter tombstoned IDs from results                                      │
│       │                                                                  │
│       ▼                                                                  │
│  Apply metadata filters (post-search, O(top_k) scan)                     │
│       │                                                                  │
│       ▼                                                                  │
│  Fetch metadata records by internal ID (O(1) mmap lookup)                │
│       │                                                                  │
│       ▼                                                                  │
│  GIL reacquired                                                          │
│       │                                                                  │
│       ▼                                                                  │
│  Return: list of SearchResult {id, score, metadata}                      │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Component Map & Responsibilities

```
┌────────────────────────────────────────────────────────────────────────────┐
│                          COMPONENT MAP                                     │
│                                                                            │
│  ┌─────────────────┐    ┌──────────────────┐    ┌─────────────────────┐    │
│  │  bindings.cpp   │───►│   index.hpp/cpp  │───►│    hnsw.hpp/cpp     │    │
│  │                 │    │                  │    │                     │    │
│  │  pybind11 glue  │    │  Public C++ API  │    │  Graph construction │    │
│  │  Type conv.     │    │  Owns all        │    │  Layer assignment   │    │
│  │  GIL mgmt       │◄───│  components      │    │  Greedy search      │    │
│  │  Exception conv │    │  Lifecycle mgmt  │    │  Neighbor selection │    │
│  └─────────────────┘    └────────┬─────────┘    └─────────────────────┘    │
│                                  │                                         │
│              ┌───────────────────┼──────────────────────┐                  │
│              ▼                   ▼                      ▼                  │
│  ┌───────────────────┐  ┌─────────────────┐  ┌──────────────────────┐      │
│  │   simd.hpp/cpp    │  │ vector_store.hpp│  │  metadata_store.hpp  │      │
│  │                   │  │      /cpp       │  │        /cpp          │      │
│  │  CPU feature det. │  │                 │  │                      │      │
│  │  AVX-512 kernels  │  │  Flat float32   │  │  Fixed-width records │      │
│  │  AVX2 kernels     │  │  contiguous arr │  │  String pool         │      │
│  │  SSE4.2 kernels   │  │  mmap backed    │  │  mmap backed         │      │
│  │  NEON kernels     │  │  Cache-aligned  │  │  O(1) lookup by ID   │      │
│  │  Scalar fallback  │  └─────────────────┘  └──────────────────────┘      │
│  └───────────────────┘                                                     │
│                                                                            │
│  ┌───────────────────┐  ┌──────────────────┐  ┌──────────────────────┐     │
│  │  persistence.hpp  │  │  updater.hpp/cpp │  │  thread_pool.hpp/cpp │     │
│  │      /cpp         │  │                  │  │                      │     │
│  │                   │  │  Insert pipeline │  │  Fixed-size pool     │     │
│  │  mmap open/close  │  │  Tombstone mgmt  │  │  Work queue          │     │
│  │  Atomic save      │  │  Compaction      │  │  Used for parallel   │     │
│  │  Manifest r/w     │  │  ID registry     │  │  batch indexing      │     │
│  │  File layout      │  └──────────────────┘  └──────────────────────┘     │
│  └───────────────────┘                                                     │
└────────────────────────────────────────────────────────────────────────────┘
```

### Component Responsibilities

| Component | Primary Responsibility | Key Interactions |
|---|---|---|
| `bindings.cpp` | pybind11 module definition, type conversion, GIL management, exception mapping | All C++ headers, Python runtime |
| `index.hpp/cpp` | Public C++ API surface, owns and coordinates all subsystems | All other components |
| `hnsw.hpp/cpp` | HNSW graph construction, layer management, greedy search, neighbor selection heuristic | `simd.hpp`, `vector_store.hpp` |
| `simd.hpp/cpp` | CPU feature detection at runtime, dispatch to best available kernel, all distance computations | Called from `hnsw.hpp` |
| `vector_store.hpp/cpp` | Flat contiguous float32 array, cache-line aligned allocation, mmap backing, grow-on-insert | `persistence.hpp` |
| `metadata_store.hpp/cpp` | Fixed-width binary metadata records, variable-length string pool, O(1) ID-based lookup | `persistence.hpp` |
| `persistence.hpp/cpp` | mmap open/close/resize, atomic save via tmp+rename, manifest read/write, file layout constants | OS mmap API |
| `updater.hpp/cpp` | Insert pipeline orchestration, tombstone tracking, compaction trigger and execution, external-to-internal ID registry | All stores, `hnsw.hpp` |
| `thread_pool.hpp/cpp` | Fixed-size worker thread pool, work queue, used for parallel batch insert | Called from `updater.hpp` |

---

## 5. The HNSW Algorithm — Theory & Design Decisions

### What HNSW Is

HNSW (Hierarchical Navigable Small World) is a graph-based approximate nearest neighbor algorithm introduced by Malkov and Yashunin in 2018. It builds a multi-layer graph where each layer is a "navigable small world" — a graph with both local connections for precision and long-range connections for fast traversal.

The key insight is that by starting the search at the top layer (fewest nodes, longest-range edges) and greedily descending to lower layers (more nodes, shorter-range edges), you can find approximate nearest neighbors in O(log n) time rather than O(n) for brute force.

```
┌──────────────────────────────────────────────────────────────────────────┐
│  HNSW LAYER STRUCTURE                                                    │
│                                                                          │
│  Layer 3  (fewest nodes — long range connections)                        │
│  ○ ─────────────────────────────────────── ○                             │
│                                                                          │
│  Layer 2                                                                 │
│  ○ ──────── ○ ─────────────── ○ ────────── ○                             │
│             │                 │                                          │
│  Layer 1    │                 │                                          │
│  ○ ── ○ ── ○ ── ○ ── ○ ── ○ ── ○ ── ○ ── ○                               │
│             │                 │                                          │
│  Layer 0  (all nodes — short range, high precision)                      │
│  ○─○─○─○─○─○─○─○─○─○─○─○─○─○─○─○─○─○─○─○─○─○─○─○                         │
│                                                                          │
│  Query enters at top layer entry point                                   │
│  Greedily follows edges toward query vector                              │
│  Descends to next layer when local minimum reached                       │
│  Layer 0 search expands to ef_search candidates                          │
│  Top-k returned from final candidate set                                 │
└──────────────────────────────────────────────────────────────────────────┘
```

### Key Parameters and Their Effects

```
┌──────────────────────────────────────────────────────────────────────────┐
│  HNSW PARAMETER GUIDE                                                    │
│                                                                          │
│  M  (default: 16)                                                        │
│  ─────────────────────────────────────────────────────────────────       │
│  Max connections per node per layer.                                     │
│  Higher M → better recall, more memory, slower insert                    │
│  Lower M  → worse recall, less memory, faster insert                     │
│  Range: 8–64. For code retrieval: 16 is well-calibrated.                 │
│                                                                          │
│  M_max0  (default: 2*M = 32)                                             │
│  ─────────────────────────────────────────────────────────────────       │
│  Max connections at layer 0 (the dense base layer).                      │
│  Always set to 2*M per the paper's recommendation.                       │
│                                                                          │
│  ef_construction  (default: 200)                                         │
│  ─────────────────────────────────────────────────────────────────       │
│  Candidate pool size during index construction.                          │
│  Higher → better index quality (recall), slower build                    │
│  Lower  → faster build, worse recall                                     │
│  Must be >= M. Typical range: 100–400.                                   │
│                                                                          │
│  ef_search  (default: 50, configurable per query)                        │
│  ─────────────────────────────────────────────────────────────────       │
│  Candidate pool size during query.                                       │
│  Higher → better recall, slower query                                    │
│  Lower  → faster query, worse recall                                     │
│  Must be >= top_k. Tunable at query time without rebuilding.             │
│                                                                          │
│  level_multiplier  (default: 1 / ln(M))                                  │
│  ─────────────────────────────────────────────────────────────────       │
│  Controls probability distribution of layer assignments.                 │
│  Paper-specified default. Do not change without benchmarking.            │
└──────────────────────────────────────────────────────────────────────────┘
```

### Layer Assignment

When a new node is inserted, its maximum layer is drawn from an exponentially decaying probability distribution. The expected number of nodes at each layer follows a geometric series, giving the pyramid structure that enables logarithmic search complexity.

The level multiplier `mL = 1 / ln(M)` is the paper-specified formula. A node assigned to layer `l` is also present in all layers below `l`. The entry point is always the node with the highest assigned layer, updated whenever a new node beats the current maximum.

### Neighbor Selection Heuristic

During insertion, when connecting a new node to its neighbors at a given layer, the simple greedy approach of taking the closest M nodes is suboptimal for recall. The paper's heuristic selects neighbors that improve coverage — preferring nodes that are close to the query AND diverse in direction. This creates better long-range routing through the graph and improves recall without increasing M.

The heuristic is implemented in `hnsw.cpp` as a separate function that can be toggled for benchmarking comparisons against the simpler nearest-first approach.

---

## 6. Distance Computation & SIMD Kernel

### Why SIMD Matters Here

The inner loop of HNSW search is repeated distance computation between the query vector and candidate vectors. For 768-dimensional float32 vectors (nomic-embed-text output), a single cosine similarity computation is 768 multiplications and 768 additions followed by normalization. This happens thousands of times per query.

SIMD (Single Instruction Multiple Data) processes 8 floats simultaneously with AVX2, 16 with AVX-512. A well-written AVX2 dot product is roughly 8× faster than scalar for this dimension size. On a real workload with hundreds of queries per second, this translates directly to user-visible latency.

### CPU Feature Detection Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│  RUNTIME DISPATCH  (simd.cpp)                                            │
│                                                                          │
│  At library load time (static initializer):                              │
│    Run CPUID instruction to detect available features                    │
│    Set function pointer to best available kernel                         │
│                                                                          │
│  Detection order (best to worst):                                        │
│                                                                          │
│  x86_64 path:                                                            │
│    AVX-512F + AVX-512BW available?                                       │
│      → use avx512_dot_product (16 floats/cycle)                          │
│    AVX2 + FMA available?                                                 │
│      → use avx2_dot_product (8 floats/cycle, FMA fused)                  │
│    SSE4.2 available?                                                     │
│      → use sse42_dot_product (4 floats/cycle)                            │
│    Fallback:                                                             │
│      → use scalar_dot_product (1 float/cycle)                            │
│                                                                          │
│  ARM path (Apple Silicon, Linux ARM):                                    │
│    NEON available? (always true on AArch64)                              │
│      → use neon_dot_product (4 floats/cycle)                             │
│    Apple Silicon with AMX?                                               │
│      → standard NEON still (AMX not exposed via intrinsics)              │
│                                                                          │
│  All paths produce bit-identical results (within float rounding)         │
│  Scalar path is the reference implementation for correctness testing     │
└──────────────────────────────────────────────────────────────────────────┘
```

### Distance Metrics Supported

| Metric | Computation | Normalization Required | Use Case |
|---|---|---|---|
| Cosine similarity | dot(A, B) after L2-norm | Normalize at insert time | Text/code embeddings (primary) |
| L2 (Euclidean) | sqrt(sum((A_i - B_i)²)) | None | Image embeddings, some ML models |
| Inner product | dot(A, B) without norm | None | Recommendation systems, some LLMs |

The primary use case for embedding-based retrieval is cosine similarity. Vectors are L2-normalized at insert time so that cosine similarity reduces to a dot product at query time — the cheapest possible distance computation.

### Batch Distance Computation

When expanding candidates at layer 0 during search, multiple distance computations happen against a fixed query vector. The SIMD kernel exposes a batch variant that processes a contiguous block of candidate vectors against the query in a single loop, enabling better cache utilization and amortizing loop overhead.

```
┌──────────────────────────────────────────────────────────────────────────┐
│  BATCH DOT PRODUCT LAYOUT                                                │
│                                                                          │
│  Query vector Q:   [q0  q1  q2  q3 ... q767]   (768 floats, in cache)    │
│                                                                          │
│  Candidates layout (cache-friendly, row-major):                          │
│  V0:  [v00 v01 v02 ... v0_767]                                           │
│  V1:  [v10 v11 v12 ... v1_767]                                           │
│  V2:  [v20 v21 v22 ... v2_767]                                           │
│  ...                                                                     │
│                                                                          │
│  AVX2 processes 8 floats of Q × 8 floats of Vi simultaneously            │
│  Inner loop: 768 / 8 = 96 AVX2 iterations per candidate                  │
│  Outer loop: number of candidates                                        │
│                                                                          │
│  Q loaded into YMM registers once, reused for all candidates             │
│  → significant cache benefit for large candidate sets                    │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 7. Memory Layout & Data Structures

### Vector Store Layout

```
┌──────────────────────────────────────────────────────────────────────────┐
│  VECTOR STORE MEMORY LAYOUT  (index.hnsw file, vectors section)          │
│                                                                          │
│  Header (64 bytes, cache-line aligned):                                  │
│    magic:        8 bytes   "RIX_VS"                                      │
│    version:      4 bytes   file format version                           │
│    dimensions:   4 bytes   vector dimensionality                         │
│    capacity:     8 bytes   allocated slot count                          │
│    count:        8 bytes   active vector count                           │
│    reserved:    32 bytes   future use, zero-filled                       │
│                                                                          │
│  Vector data (cache-line aligned at 64 bytes):                           │
│  Slot 0:   [f0  f1  f2  f3 ... f767]  (768 × 4 = 3072 bytes)             │
│  Slot 1:   [f0  f1  f2  f3 ... f767]                                     │
│  ...                                                                     │
│  Slot N:   (padding to next cache-line boundary if needed)               │
│                                                                          │
│  Slots are append-only. Deleted vectors are tombstoned, not zeroed.      │
│  Slot index = internal integer ID.                                       │
│  mmap grows file when capacity exceeded (doubles current capacity).      │
└──────────────────────────────────────────────────────────────────────────┘
```

### HNSW Graph Layout

```
┌──────────────────────────────────────────────────────────────────────────┐
│  HNSW GRAPH LAYOUT  (index.hnsw file, graph section)                     │
│                                                                          │
│  Per-node record (variable length due to layer count):                   │
│                                                                          │
│  Node header (fixed, 16 bytes):                                          │
│    internal_id:   4 bytes                                                │
│    max_layer:     2 bytes   highest layer this node exists in            │
│    reserved:     10 bytes                                                │
│                                                                          │
│  Per-layer neighbor list (for each layer 0..max_layer):                  │
│    neighbor_count: 2 bytes                                               │
│    neighbor_ids:   neighbor_count × 4 bytes  (internal IDs)              │
│                                                                          │
│  Layer 0 uses M_max0 = 32 max neighbors                                  │
│  Layers 1+ use M_max = 16 max neighbors                                  │
│                                                                          │
│  Graph section is separately mmap'd from vector section                  │
│  Node records stored in insertion order                                  │
│  Node offset table (ID → file offset): stored in header region           │
└──────────────────────────────────────────────────────────────────────────┘
```

### ID Registry

```
┌──────────────────────────────────────────────────────────────────────────┐
│  ID REGISTRY  (in-memory, rebuilt from manifest on load)                 │
│                                                                          │
│  Purpose: map between external string IDs (e.g. "src/auth.py:47-89")     │
│           and internal integer IDs (slot index in vector store)          │
│                                                                          │
│  external_to_internal:  unordered_map<string, uint32_t>                  │
│  internal_to_external:  vector<string>  (indexed by internal ID)         │
│                                                                          │
│  Stored in manifest file at save time.                                   │
│  Loaded into memory at open time.                                        │
│  Not mmap'd — small enough to keep in heap.                              │
│  For 500K entries: ~50MB RAM (manageable).                               │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 8. Persistence & Memory-Mapped I/O

### File Layout

```
~/.local/share/rixdb/index/
├── index.manifest     JSON: version, dim, metric, count, params, string table
├── index.hnsw         Binary: graph structure + flat vector data
├── index.meta         Binary: metadata records + string pool
└── index.tombstone    Binary: list of tombstoned internal IDs
```

### mmap Strategy

```
┌──────────────────────────────────────────────────────────────────────────┐
│  MMAP LIFECYCLE                                                          │
│                                                                          │
│  OPEN                                                                    │
│    open() → get file descriptor                                          │
│    fstat() → get current file size                                       │
│    mmap(MAP_SHARED, PROT_READ|PROT_WRITE) → get base pointer             │
│    Validate header magic and version                                     │
│    Load manifest (small JSON, heap-allocated)                            │
│    Rebuild ID registry from manifest string table                        │
│    Target cold load time: <100ms regardless of file size                 │
│    (OS page cache handles actual data loading lazily)                    │
│                                                                          │
│  GROW  (when capacity exceeded during insert)                            │
│    munmap() existing mapping                                             │
│    ftruncate() to new size (double current capacity)                     │
│    mmap() new mapping                                                    │
│    Update header capacity field                                          │
│    Windows: CreateFileMapping / MapViewOfFile equivalent                 │
│                                                                          │
│  SAVE  (atomic write, no corruption on crash)                            │
│    msync() current mmap to flush dirty pages                             │
│    Write new manifest to index.manifest.tmp                              │
│    rename(index.manifest.tmp, index.manifest) — atomic on POSIX          │
│    Windows: MoveFileExW with MOVEFILE_REPLACE_EXISTING                   │
│                                                                          │
│  CLOSE                                                                   │
│    msync() → ensure all dirty pages flushed                              │
│    munmap() → release mapping                                            │
│    close() → release file descriptor                                     │
└──────────────────────────────────────────────────────────────────────────┘
```

### Crash Safety Guarantees

The mmap'd files are always in a valid state on disk because writes go through the OS page cache and the HNSW graph maintains internal consistency at the node level. A crash during insert may leave a partially-inserted node — on reload, any node that appears in the vector store but not in the HNSW graph is detected during manifest validation and tombstoned automatically. The manifest is always written last and atomically, so it is always consistent with the data files it describes.

---

## 9. Metadata Store

### What Metadata rixdb Carries

For a code retrieval use case, every indexed chunk typically carries:

| Field | Type | Purpose |
|---|---|---|
| `filepath` | string | Relative path from project root |
| `start_line` | uint32 | First line of the chunk |
| `end_line` | uint32 | Last line of the chunk |
| `language` | string | Detected programming language |
| `symbol` | string | Function/class name if AST-parsed |
| `file_mtime` | uint64 | File modification time (for incremental updates) |
| `chunk_hash` | char[64] | SHA256 hex of chunk content (for dedup) |
| `snippet` | string | First 5 lines preview (for search results) |

### Binary Record Format

```
┌─────────────────────────────────────────────────────────────────────────┐
│  METADATA RECORD FORMAT  (index.meta file)                              │
│                                                                         │
│  Fixed-width section (64 bytes per record):                             │
│    internal_id:   4 bytes                                               │
│    start_line:    4 bytes                                               │
│    end_line:      4 bytes                                               │
│    file_mtime:    8 bytes                                               │
│    chunk_hash:   32 bytes   (SHA256, hex-encoded)                       │
│    filepath_off:  4 bytes   offset into string pool                     │
│    language_off:  4 bytes   offset into string pool                     │
│    symbol_off:    4 bytes   offset into string pool                     │
│    snippet_off:   4 bytes   offset into string pool                     │
│                             (total: 72 bytes, padded to 80)             │
│                                                                         │
│  String pool section:                                                   │
│    Contiguous null-terminated strings                                   │
│    Appended in insertion order                                          │
│    Offsets stored in fixed-width section above                          │
│    Empty string at offset 0 (sentinel for null fields)                  │
│                                                                         │
│  Lookup by internal_id: O(1)                                            │
│    record_ptr = base + header_size + (internal_id × record_size)        │
│    string_ptr = string_pool_base + record.filepath_off                  │
└─────────────────────────────────────────────────────────────────────────┘
```

### Metadata API

The metadata schema is not hardcoded into the C++ core. The fixed-width section stores only the fields that are universally needed for retrieval (the four string offsets, mtime, hash, line range). The specific meaning of each string slot is defined by the Python consumer through a schema declaration at index creation time. This keeps the C++ core general-purpose — one consumer uses it for code chunk metadata, another for document paragraphs, another for image captions.

---

## 10. Incremental Update Engine

### The Problem with Static Indices

Most ANN libraries build indices in batch — you collect all vectors, build the index once, and it's read-only. For any application where content changes frequently, this is unacceptable. Stale vectors must be replaceable without a full rebuild.

### Insert Pipeline

```
┌──────────────────────────────────────────────────────────────────────────┐
│  INSERT PIPELINE                                                         │
│                                                                          │
│  Input: external_id (chunk hash), vector, metadata                       │
│                                                                          │
│  1. DEDUPLICATION CHECK                                                  │
│     Look up external_id in ID registry                                   │
│     If exists → schedule old internal_id for tombstone                   │
│                                                                          │
│  2. SLOT ALLOCATION                                                      │
│     Check free_list (recycled slots from compaction)                     │
│     If free_list empty → append to end of vector store                   │
│     Assign new internal_id                                               │
│                                                                          │
│  3. VECTOR WRITE                                                         │
│     L2-normalize if cosine metric                                        │
│     Write to vector store slot (memcpy to mmap'd region)                 │
│                                                                          │
│  4. METADATA WRITE                                                       │
│     Append fixed-width record to metadata store                          │
│     Append strings to string pool                                        │
│                                                                          │
│  5. HNSW INSERT                                                          │
│     Generate random layer via level_multiplier                           │
│     Search from entry point to find nearest neighbors at each layer      │
│     Write bidirectional edges                                            │
│     Update entry point if new max layer                                  │
│                                                                          │
│  6. REGISTRY UPDATE                                                      │
│     external_to_internal[external_id] = new_internal_id                  │
│     internal_to_external[new_internal_id] = external_id                  │
└──────────────────────────────────────────────────────────────────────────┘
```

### Tombstone Delete

```
┌──────────────────────────────────────────────────────────────────────────┐
│  TOMBSTONE DELETE                                                        │
│                                                                          │
│  Why tombstones instead of true deletion:                                │
│  HNSW graphs are expensive to repair after node removal.                 │
│  Removing a node and re-routing all its edges is O(M × ef) per node.     │
│  Tombstoning is O(1) and search filters tombstoned results post-query.   │
│                                                                          │
│  Delete operation:                                                       │
│  1. Add internal_id to tombstone set (in-memory hash set)                │
│  2. Append internal_id to index.tombstone file                           │
│  3. Remove from external_to_internal registry                            │
│                                                                          │
│  Query behavior:                                                         │
│  Results containing tombstoned IDs are filtered before return            │
│  ef_search is slightly over-requested to account for tombstone waste     │
│                                                                          │
│  Tombstone overhead grows with accumulated deletes.                      │
│  Compaction triggered when: tombstone_count > threshold (default 10%)    │
└──────────────────────────────────────────────────────────────────────────┘
```

### Compaction

```
┌──────────────────────────────────────────────────────────────────────────┐
│  COMPACTION  (triggered automatically or on demand)                      │
│                                                                          │
│  Trigger conditions:                                                     │
│    tombstone_count / total_count > 0.10   (10% waste threshold)          │
│    Manual: db.compact()                                                  │
│                                                                          │
│  Compaction process:                                                     │
│  1. Create new empty vector store, metadata store, HNSW index            │
│  2. Iterate all non-tombstoned internal IDs                              │
│  3. Copy vectors and metadata to new stores with new sequential IDs      │
│  4. Rebuild HNSW index from scratch over live vectors only               │
│     (parallel batch insert using thread pool)                            │
│  5. Rebuild ID registry                                                  │
│  6. Atomic rename: new files replace old files                           │
│  7. Clear tombstone file                                                 │
│                                                                          │
│  Compaction is expensive (O(n log n) HNSW rebuild) but infrequent.       │
│  For typical usage: rarely needed — most updates touch dozens of files, │
│  not thousands.                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 11. Thread Safety & Concurrency Model

### Design Choice: Single-Writer, Many-Reader

Full lock-free concurrent writes to an HNSW graph are possible (hnswlib implements this) but significantly increase implementation complexity and are prone to subtle race conditions. For the typical embedded use case, writes happen in a batch update phase and reads happen during the application logic phase. These are temporally separated — there is no need for concurrent read-write.

```
┌──────────────────────────────────────────────────────────────────────────┐
│  CONCURRENCY MODEL                                                       │
│                                                                          │
│  Write path:                                                             │
│    Acquire exclusive write mutex before any insert/delete/compact        │
│    Release after operation completes                                     │
│    All write operations are single-threaded from the index's perspective │
│                                                                          │
│  Read path (search):                                                     │
│    Acquire shared read mutex (multiple concurrent readers allowed)       │
│    Read operations are safe to run in parallel                           │
│    HNSW graph and vector data are immutable during search                │
│                                                                          │
│  Batch insert parallelism:                                               │
│    The thread pool parallelizes HNSW insertions within a batch           │
│    Each insertion acquires a fine-grained per-node lock for edge writes  │
│    This is the hnswlib approach: per-node mutexes, not global            │
│    Reduces contention while maintaining safety                           │
│                                                                          │
│  Python GIL interaction:                                                 │
│    GIL released during any operation > ~1ms                              │
│    This allows Python threads to run while C++ does heavy work           │
│    GIL reacquired before returning Python objects                        │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 12. Python Binding Layer (pybind11)

### Design Philosophy for the Bindings

The Python API should feel like it was designed for Python, not like a thin wrapper over C++. Python developers should not need to understand C++ memory management, integer ID internals, or mmap details. Error messages should be Python exceptions with human-readable messages, not C++ error codes.

### Type Conversion Map

| Python Type | C++ Type | Direction | Notes |
|---|---|---|---|
| `numpy.ndarray` (float32) | `const float*` + `size_t` | Python → C++ | Zero-copy via buffer protocol |
| `numpy.ndarray` (float32, 2D) | `const float*` + `n` + `dim` | Python → C++ | Batch insert/search, row-major |
| `list[str]` | `std::vector<std::string>` | Both | External IDs |
| `list[dict]` | `std::vector<MetadataRecord>` | Python → C++ | Metadata per vector |
| `list[SearchResult]` | `std::vector<SearchResult>` | C++ → Python | Query results |
| `dict` (SearchResult) | `SearchResult` struct | C++ → Python | score, id, metadata fields |
| `RixError` (Python) | `RixException` (C++) | C++ → Python | All C++ exceptions mapped |

### GIL Release Strategy

```
┌──────────────────────────────────────────────────────────────────────────┐
│  GIL MANAGEMENT                                                          │
│                                                                          │
│  GIL RELEASED for:                                                       │
│    upsert() with any batch size                                          │
│    search() — entire HNSW traversal                                      │
│    compact() — entire rebuild operation                                  │
│    load() — mmap open + manifest parse                                   │
│                                                                          │
│  GIL HELD for:                                                           │
│    Type conversion Python → C++ (before operation)                       │
│    Type conversion C++ → Python (after operation)                        │
│    Exception construction and raising                                    │
│                                                                          │
│  Implementation: py::gil_scoped_release release; at operation start      │
│  pybind11 handles reacquisition automatically at scope exit              │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 13. Public API Design

### Python API

```
┌──────────────────────────────────────────────────────────────────────────┐
│  PYTHON API SURFACE                                                      │
│                                                                          │
│  CLASS  rix.Index                                                        │
│  ─────────────────────────────────────────────────────────────────────   │
│                                                                          │
│  Index objects are never constructed directly. Always use one of the     │
│  three class methods below. The constructor is private.                  │
│                                                                          │
│  CLASS METHODS  (entry points for creating or opening an index)          │
│    Index.create(dim, metric, path, params) → Index                       │
│      dim:     int      vector dimensionality (required)                  │
│      metric:  str      "cosine" | "l2" | "ip"  (default: "cosine")       │
│      path:    str      directory path for persistence files              │
│      params:  dict     optional HNSW tuning overrides                    │
│      Creates a new empty index. Fails if files already exist.            │
│                                                                          │
│    Index.open(path) → Index                                              │
│      path:    str      directory path containing existing index files    │
│      Opens existing index. Reads metric and dim from manifest.           │
│      Raises IndexNotFound (rix.IOError) if path does not exist or        │
│      contains no index manifest.                                         │
│      Raises CorruptIndex (rix.CorruptError) if files exist but the       │
│      header magic or format version does not match — indicating a        │
│      truncated, incompatible, or corrupted index.                        │
│                                                                          │
│    Index.open_or_create(dim, metric, path, params) → Index               │
│      Opens if a valid index exists at path, creates one if not.          │
│      The most convenient entry point for application code.               │
│      dim, metric, params only used when creating — ignored on open.      │
│                                                                          │
│  WRITE METHODS                                                           │
│    upsert(ids, vectors, metadata) → int                                  │
│      ids:      list[str]             external string IDs                 │
│      vectors:  np.ndarray[float32]   shape (n, dim)                      │
│      metadata: list[dict]            one dict per vector                 │
│      returns:  number of vectors upserted                                │
│      behavior: insert new, replace existing (by id)                      │
│                                                                          │
│    delete(ids) → int                                                     │
│      ids:      list[str]             external string IDs to delete       │
│      returns:  number of vectors deleted                                 │
│      behavior: tombstone, compaction triggered if threshold reached      │
│                                                                          │
│    compact() → CompactionStats                                           │
│      Force compaction regardless of tombstone count.                     │
│      Returns: before_count, after_count, duration_ms                     │
│                                                                          │
│  READ METHODS                                                            │
│    search(vector, top_k, ef_search, filters) → list[SearchResult]        │
│      vector:    np.ndarray[float32]   shape (dim,)                       │
│      top_k:     int                   results to return (default: 10)    │
│      ef_search: int                   candidate pool (default: 50)       │
│      filters:   dict                  metadata field equality filters    │
│      returns:   list of SearchResult(id, score, metadata)                │
│                                                                          │
│    search_batch(vectors, top_k, ef_search) → list[list[SearchResult]]    │
│      vectors:   np.ndarray[float32]   shape (n, dim)                     │
│      top_k:     int                   results per query (default: 10)    │
│      ef_search: int                   candidate pool (default: 50)       │
│      Parallel batch search using thread pool.                            │
│      Returns one result list per input query vector.                     │
│                                                                          │
│    get(ids) → list[dict | None]                                          │
│      Fetch metadata for specific IDs without ANN search.                 │
│                                                                          │
│  UTILITY METHODS                                                         │
│    stats() → IndexStats                                                  │
│      Returns: count, tombstone_count, capacity, dim, metric,             │
│               file_sizes, index_path                                     │
│                                                                          │
│    list_ids(prefix) → list[str]                                          │
│      List all external IDs, optionally filtered by prefix.               │
│                                                                          │
│    contains(id) → bool                                                   │
│      Check if an external ID exists in the index.                        │
│                                                                          │
│    close()                                                               │
│      Flush and close all mmap'd files. Called automatically by __del__   │
│                                                                          │
│  CONTEXT MANAGER                                                         │
│    Supports with rix.Index.open(path) as db:                             │
│    Calls close() on __exit__                                             │
└──────────────────────────────────────────────────────────────────────────┘
```

### SearchResult Object

```
┌──────────────────────────────────────────────────────────────────────────┐
│  SearchResult                                                            │
│                                                                          │
│  id:        str     external ID (e.g. "src/auth/tokens.py:47-89")        │
│  score:     float   cosine similarity (0.0–1.0, higher = more similar)   │
│  metadata:  dict    all metadata fields stored at insert time            │
│                                                                          │
│  repr:  SearchResult(id='src/auth/tokens.py:47-89', score=0.912)         │
└──────────────────────────────────────────────────────────────────────────┘
```

### C++ API

The C++ API mirrors the Python API but uses C++ types directly. It is documented separately and intended for users who want to embed rixdb in a C++ application without Python. The C++ API is the canonical interface — the Python bindings are a thin projection of it.

---

## 14. Configuration & Tuning Parameters

### Index Creation Parameters

| Parameter | Default | Range | Effect |
|---|---|---|---|
| `M` | 16 | 8–64 | Connections per node. Higher = better recall, more RAM |
| `ef_construction` | 200 | M–500 | Build quality. Higher = better recall, slower build |
| `M_max0` | 32 (2×M) | M–128 | Layer-0 connections. Set automatically unless overridden |
| `level_multiplier` | 1/ln(M) | 0.1–1.0 | Layer probability. Paper default is optimal in most cases |
| `seed` | 42 | any int | RNG seed for level assignment. Fixed for reproducible builds |

### Runtime Query Parameters

| Parameter | Default | Range | Effect |
|---|---|---|---|
| `ef_search` | 50 | top_k–500 | Query candidate pool. Higher = better recall, slower |
| `top_k` | 10 | 1–ef_search | Results returned |

### Compaction Parameters

| Parameter | Default | Effect |
|---|---|---|
| `tombstone_threshold` | 0.10 | Fraction of tombstoned vectors that triggers auto-compaction |
| `auto_compact` | true | Whether to compact automatically when threshold reached |

### Recommended Profiles

```
┌──────────────────────────────────────────────────────────────────────────┐
│  TUNING PROFILES                                                         │
│                                                                          │
│  PROFILE: "code_retrieval_default"                                       │
│    M=16, ef_construction=200, ef_search=50                               │
│    Good balance for 10K–500K code chunks.                                │
│    Target: Recall@10 ≥ 0.95, query latency <50ms                         │
│                                                                          │
│  PROFILE: "high_recall"                                                  │
│    M=32, ef_construction=400, ef_search=100                              │
│    For applications where recall is critical.                            │
│    Target: Recall@10 ≥ 0.97, query latency <80ms, 2× RAM                 │
│                                                                          │
│  PROFILE: "low_memory"                                                   │
│    M=8, ef_construction=100, ef_search=30                                │
│    For resource-constrained environments.                                │
│    Target: Recall@10 ≥ 0.93, query latency <10ms, 0.5× RAM               │
│                                                                          │
│  PROFILE: "fast_build"                                                   │
│    M=16, ef_construction=100, ef_search=50                               │
│    For frequent full rebuilds on small corpora.                          │
│    Build time 2× faster, recall slightly lower                           │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 15. Error Handling & Safety Model

### Error Taxonomy

| Error Class | Condition | Python Exception | C++ Exception |
|---|---|---|---|
| `DimensionMismatch` | Vector dim ≠ index dim | `rix.DimensionError` | `RixDimensionException` |
| `InvalidMetric` | Unknown metric string | `rix.ConfigError` | `RixConfigException` |
| `IndexNotFound` | open() on missing path | `rix.IOError` | `RixIOException` |
| `CorruptIndex` | Header magic/version mismatch | `rix.CorruptError` | `RixCorruptException` |
| `IDNotFound` | delete/get on unknown ID | `rix.KeyError` | `RixKeyException` |
| `WriteConflict` | Concurrent write attempted | `rix.ConcurrencyError` | `RixConcurrencyException` |
| `DiskFull` | mmap grow fails | `rix.IOError` | `RixIOException` |
| `InvalidParameter` | M < 2, ef_construction < M, etc. | `rix.ConfigError` | `RixConfigException` |

### Safety Invariants

These invariants are maintained at all times and validated during testing:

The vector store and HNSW graph are always consistent at the node level. A crash between a vector write and its graph insertion is recovered at load time by detecting orphaned vector slots.

The metadata store record count always equals the vector store slot count. Records are written in the same transaction as vector slots.

The manifest is always the last file written and reflects the committed state. Any in-progress write that did not complete a manifest update is treated as uncommitted on next load.

A tombstoned ID is never returned by search. The tombstone set is checked before every result is returned to the caller.

---

## 16. Benchmarking Strategy

### Why Benchmarking Is First-Class

Every performance claim in this plan must be backed by a reproducible benchmark. The benchmark suite is part of the repository, not an afterthought. These are design targets. Once Phase B is complete and benchmarks are measured, the CI pipeline will run them on every PR to catch regressions.

### Benchmark Dimensions

```
┌──────────────────────────────────────────────────────────────────────────┐
│  BENCHMARK MATRIX                                                        │
│                                                                          │
│  Varying: corpus size                                                    │
│    1K, 10K, 50K, 100K, 250K, 500K vectors                                │
│                                                                          │
│  Varying: dimensionality                                                 │
│    256, 384, 768, 1024, 1536 dimensions                                  │
│                                                                          │
│  Metrics measured:                                                       │
│    Build time (seconds, wall clock)                                      │
│    Query latency P50 / P95 / P99 (milliseconds)                          │
│    Recall@10 (ground truth from brute force)                             │
│    Cold load time (milliseconds, index already on disk)                  │
│    Memory usage (RSS delta after open)                                   │
│    Insert throughput (vectors/second for batch insert)                   │
│                                                                          │
│  Comparison baselines:                                                   │
│    hnswlib (the reference HNSW implementation)                           │
│    ChromaDB (the Python default backend)                                 │
│    brute-force numpy (O(n) scalar, recall = 1.0 by definition)           │
└──────────────────────────────────────────────────────────────────────────┘
```

### Recall Measurement

```
┌──────────────────────────────────────────────────────────────────────────┐
│  RECALL@K MEASUREMENT METHODOLOGY                                        │
│                                                                          │
│  1. Generate synthetic dataset: N random float32 vectors of dim D        │
│     L2-normalized if using cosine metric                                 │
│                                                                          │
│  2. Generate Q query vectors (Q = 1000 for statistical stability)        │
│                                                                          │
│  3. Compute ground truth:                                                │
│     Brute-force top-K for every query over entire dataset                │
│     O(Q × N × D) operations, done once with numpy                        │
│                                                                          │
│  4. Run rixdb ANN search for same queries                                │
│                                                                          │
│  5. Recall@K = mean over all queries of:                                 │
│     |ANN_results ∩ ground_truth_results| / K                             │
│                                                                          │
│  Target: Recall@10 ≥ 0.95 at default parameters (M=16, ef_search=50)     │
│  This is the industry-standard minimum for production ANN systems.       │
└──────────────────────────────────────────────────────────────────────────┘
```

### CI Performance Gates

After Phase B is complete and reference benchmarks have been established, CI performance gates will be enabled. At that point, benchmarks will run on every PR targeting `main`, and a PR will be blocked from merging if any of the following conditions hold:
- Query latency P95 regresses more than 25% from the measured baseline on the 100K reference dataset
- Recall@10 drops below 0.95 at default parameters
- Cold load time exceeds 100ms for any dataset size

---

## 17. Testing Strategy

### Test Pyramid

```
┌──────────────────────────────────────────────────────────────────────────┐
│                                  ▲                                       │
│                                 ╱ ╲   INTEGRATION & BENCHMARK TESTS      │
│                                ╱───╲  Python API roundtrip               │
│                               ╱     ╲  Persistence across open/close     │
│                              ╱       ╲  Incremental update correctness   │
│                             ╱         ╲  Recall benchmarks               │
│                            ▼───────────▼  Cross-platform validation      │
│                                                                          │
│              ┌──────────────────────────────────────┐                    │
│              │        C++ UNIT TESTS  (Catch2)       │                   │
│              │  HNSW correctness vs brute force      │                   │
│              │  SIMD vs scalar output identity       │                   │
│              │  Metadata store read/write roundtrip  │                   │
│              │  Vector store grow/shrink             │                   │
│              │  mmap open/close/crash recovery       │                   │
│              │  Tombstone + compaction cycle         │                   │
│              │  ID registry consistency              │                   │
│              │  Atomic save correctness              │                   │
│              └──────────────────────────────────────┘                    │
│                                                                          │
│   ┌──────────────────────────────────────────────────────────────────┐   │
│   │                 PYTHON UNIT TESTS  (pytest)                      │   │
│   │   API shape validation (dim check, metric check)                 │   │
│   │   Type conversion correctness (numpy dtype, dict fields)         │   │
│   │   Exception types and messages                                   │   │
│   │   Context manager (with statement, close on exit)                │   │
│   │   SearchResult field access                                      │   │
│   │   Batch search output shape                                      │   │
│   └──────────────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────────────┘
```

### Key Test Scenarios

**SIMD correctness testing** is the highest-stakes test. Every SIMD kernel is tested for output identity against the scalar reference implementation on the same input. Tests run on hundreds of random vectors at multiple dimensions. Any numerical divergence beyond float32 rounding is a bug.

**Crash recovery testing** simulates crashes at different points in the insert pipeline by forcefully terminating the process and verifying the index loads cleanly and consistently on the next open.

**Incremental update testing** verifies that after N inserts, M deletes, and a compaction, the live vector count and query results are identical to a fresh index built from the surviving vectors.

**Cross-platform consistency** verifies that an index built on Linux x86_64 loads correctly on macOS ARM64 and produces the same query results. Endianness is fixed to little-endian in the file format.

---

## 18. Build System & Cross-Platform Strategy

### Build Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│  BUILD SYSTEM                                                            │
│                                                                          │
│  CMakeLists.txt (root)                                                   │
│    cmake_minimum_required: 3.21                                          │
│    C++ standard: C++17                                                   │
│    Targets:                                                              │
│      rix_core    STATIC library (core engine, no pybind11)               │
│      rix_test    Catch2 test executable (links rix_core)                 │ 
│      rixdb         Python extension module (links rix_core +             │
│                    pybind11, built only when RIX_PYTHON=ON)              │
│      rix_bench   Benchmark executable (links rix_core)                   │ 
│                                                                          │
│  pyproject.toml (root)                                                   │
│    build-backend: scikit-build-core                                      │
│    CMake options passed through                                          │
│    Python package metadata                                               │
│                                                                          │
│  SIMD compilation flags:                                                 │
│    Linux/macOS GCC/Clang:                                                │
│      -O3 -march=native (development)                                     │
│      -O3 -mavx2 -mfma (AVX2 wheel)                                       │
│      -O3 -mavx512f (AVX-512 wheel, separate target)                      │
│    Windows MSVC:                                                         │
│      /O2 /arch:AVX2                                                      │
│    ARM (Linux aarch64, macOS arm64):                                     │
│      -O3 (NEON enabled by default on AArch64)                            │
└──────────────────────────────────────────────────────────────────────────┘
```

### Cross-Platform Matrix

```
┌──────────────────────────────────────────────────────────────────────────┐
│  PLATFORM SUPPORT MATRIX                                                 │
│                                                                          │
│  Platform           SIMD         Compiler    mmap API      Status        │
│  ─────────────────────────────────────────────────────────────────────   │
│  Linux x86_64       AVX2/AVX-512  GCC/Clang  POSIX mmap   Primary        │
│  Linux aarch64      NEON          GCC/Clang  POSIX mmap   Primary        │
│  macOS x86_64       AVX2          Clang      POSIX mmap   Primary        │
│  macOS arm64        NEON          Clang      POSIX mmap   Primary        │
│  Windows x86_64     AVX2          MSVC       Win32 mmap   Primary        │
│  Windows arm64      NEON          MSVC       Win32 mmap   Phase 4        │
│                                                                          │
│  Windows mmap uses CreateFileMapping / MapViewOfFile                     │
│  Abstracted behind persistence.hpp so core engine is platform-agnostic   │
└──────────────────────────────────────────────────────────────────────────┘
```

### SIMD Feature Detection at Build vs Runtime

Build-time flags control which SIMD code paths are compiled into the binary. Runtime CPU detection selects the best path available. Wheels are built with AVX2 as the minimum x86 requirement (available on all Intel/AMD CPUs since ~2013). An AVX-512 variant may be distributed as a separate optional wheel in a later phase.

---

## 19. Packaging & Distribution

### PyPI Distribution Strategy

```
┌──────────────────────────────────────────────────────────────────────────┐
│  WHEEL DISTRIBUTION  (GitHub Actions CI)                                 │
│                                                                          │
│  Trigger: push to release tag (v0.x.x)                                   │
│                                                                          │
│  Build matrix:                                                           │
│    ubuntu-latest    × python 3.11, 3.12, 3.13  × x86_64                  │
│    ubuntu-latest    × python 3.11, 3.12, 3.13  × aarch64 (QEMU)          │
│    macos-13         × python 3.11, 3.12, 3.13  × x86_64                  │
│    macos-14         × python 3.11, 3.12, 3.13  × arm64                   │
│    windows-latest   × python 3.11, 3.12, 3.13  × x86_64                  │
│                                                                          │
│  Tool: cibuildwheel — standard industry tool for binary wheel CI         │
│                                                                          │
│  Each wheel:                                                             │
│    Self-contained .so / .pyd                                             │
│    No runtime deps beyond libc / libc++                                  │
│    Tagged with PEP 425 platform tags                                     │
│    Tested with a smoke test before upload                                │
│                                                                          │
│  Source distribution:                                                    │
│    sdist also published                                                  │
│    Users with uncommon platforms build from source                       │
│    Requires: C++17 compiler, CMake 3.21+, Python dev headers             │
│                                                                          │
│  Installation:                                                           │
│    pip install rixdb                      # gets pre-built wheel         │
│    pip install rixdb --no-binary rixdb    # forces source build          │
└──────────────────────────────────────────────────────────────────────────┘
```

### Versioning

Semantic versioning strictly. API stability guaranteed within a major version. File format version stored in manifest — old indices are migrated automatically on open when a format upgrade is needed, or a clear error is raised if migration is not possible.

---

## 20. Project Structure

```
rixdb/
│
├── src/                          C++ source
│   ├── hnsw.cpp                  HNSW graph construction and search
│   ├── simd.cpp                  CPU detection + all SIMD kernels
│   ├── vector_store.cpp          Flat float32 array, mmap backing
│   ├── metadata_store.cpp        Fixed-width records + string pool
│   ├── persistence.cpp           mmap lifecycle, atomic save, manifest
│   ├── updater.cpp               Insert/delete pipeline, compaction
│   ├── thread_pool.cpp           Fixed-size worker pool + work queue
│   ├── index.cpp                 Public C++ API, component orchestration
│   └── bindings.cpp              pybind11 Python module definition
│
├── include/
│   ├── rixdb/
│   │   ├── hnsw.hpp
│   │   ├── simd.hpp
│   │   ├── vector_store.hpp
│   │   ├── metadata_store.hpp
│   │   ├── persistence.hpp
│   │   ├── updater.hpp
│   │   ├── thread_pool.hpp
│   │   ├── index.hpp             Public C++ API header
│   │   └── types.hpp             Shared structs: MetadataRecord, SearchResult
│   └── rix.hpp                 Single-include convenience header
│
├── python/
│   └── rixdb/
│       ├── __init__.py           Re-exports from compiled extension
│       └── py.typed              PEP 561 marker for type checkers
│
├── stubs/
│   └── rix.pyi                 Python type stubs for IDE support
│
├── tests/
│   ├── cpp/                      Catch2 C++ unit tests
│   │   ├── test_hnsw.cpp
│   │   ├── test_simd.cpp
│   │   ├── test_vector_store.cpp
│   │   ├── test_metadata_store.cpp
│   │   ├── test_persistence.cpp
│   │   ├── test_updater.cpp
│   │   └── CMakeLists.txt
│   │
│   └── python/                   pytest Python tests
│       ├── test_api.py
│       ├── test_persistence.py
│       ├── test_incremental.py
│       ├── test_recall.py
│       └── conftest.py
│
├── benchmarks/
│   ├── bench_query.cpp           C++ query latency benchmark
│   ├── bench_build.cpp           C++ index build benchmark
│   ├── bench_python.py           Python-level benchmark + comparison
│   └── datasets/
│       └── generate.py           Synthetic dataset generator
│
├── docs/
│   ├── architecture.md           This document
│   ├── api_reference.md          Full Python + C++ API reference
│   ├── tuning_guide.md           Parameter tuning for different use cases
│   ├── file_format.md            Binary format specification
│   └── contributing.md
│
├── .github/
│   └── workflows/
│       ├── ci.yml                Build, test, benchmark on every PR
│       └── release.yml           Build + publish wheels on tag push
│
├── CMakeLists.txt                Root CMake definition
├── pyproject.toml                Python package metadata + scikit-build-core
├── CHANGELOG.md
└── README.md
```

---

## 21. Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Core language | C++17 | Primary implementation language |
| Build system | CMake 3.21+ | Cross-platform build definition |
| Python packaging | scikit-build-core | Integrates CMake with Python packaging |
| Python bindings | pybind11 | C++ → Python type mapping and GIL management |
| SIMD | AVX-512 / AVX2 / SSE4.2 / NEON | Vectorized distance computation |
| Testing (C++) | Catch2 v3 | C++ unit and integration testing |
| Testing (Python) | pytest | Python API and recall testing |
| Wheel building | cibuildwheel | Cross-platform binary wheel CI |
| CI/CD | GitHub Actions | Build, test, benchmark, release pipeline |
| Benchmarking | Custom C++ harness + Python scripts | Reproducible performance tracking |
| Type stubs | pybind11-stubgen | Auto-generated `.pyi` files |
| Documentation | Markdown + optional Sphinx | API reference and architecture docs |

### Intentionally Excluded

No Boost. No external JSON library (manifest uses a minimal hand-rolled parser to avoid deps). No third-party SIMD wrappers (use intrinsics directly for control). No BLAS/LAPACK (dot product is simple enough to write ourselves and we need SIMD control). No memory allocator libraries (standard allocator is fine at this scale).

---

## 22. Development Phases & Roadmap

### Phase A — Correct Scalar Implementation

Goal: a working, tested, correct HNSW index in C++ with Python bindings, using only scalar distance computation. No SIMD. No mmap. No parallelism. Just correct.

Deliverables:
- HNSW graph construction and greedy search (scalar only)
- Vector store (heap-allocated, no mmap yet)
- Metadata store (fixed-width binary, no mmap yet)
- Persistence via simple fwrite/fread (not mmap yet)
- pybind11 bindings with basic Python API
- Recall@10 ≥ 0.95 verified against brute-force baseline
- Full C++ unit test suite passing
- Basic Python API tests passing

Milestone: can index 10K 768-dim vectors, query correctly, save and reload. Results are identical to brute-force within float rounding.

---

### Phase B — Performance: SIMD + mmap

Goal: replace scalar distance with SIMD, replace fread/fwrite persistence with mmap, add GIL release. Query latency target met.

Deliverables:
- Runtime CPU feature detection
- AVX2 dot product kernel (primary target)
- SSE4.2 fallback kernel
- NEON kernel for ARM
- Scalar path preserved as reference for correctness tests
- SIMD vs scalar output identity tests
- mmap-backed vector store and metadata store
- Cold load time under 100ms on 500K vector dataset (target — to be measured)
- Query latency under 20ms at 100K vectors on CI hardware (target — to be measured)
- Benchmark suite running in CI

Milestone: performance targets met. Benchmarks run on every commit.

---

### Phase C — Incremental Updates + Compaction

Goal: insert and delete work correctly without full rebuilds. Compaction maintains index health.

Deliverables:
- External-to-internal ID registry
- Tombstone delete implementation
- Auto-compaction trigger
- Full compaction rebuild pipeline
- Atomic save via tmp+rename
- Crash recovery on next open
- Incremental update correctness tests
- Compaction cycle correctness tests

Milestone: incremental update workflow works correctly — insert, delete, and upsert without full rebuild.

---

### Phase D — Parallel Batch Insert + Thread Safety

Goal: large batch inserts are parallelized. Concurrent reads are safe. API is thread-safe.

Deliverables:
- Thread pool implementation
- Per-node mutex for parallel HNSW insertions
- Shared/exclusive read-write lock for index-level operations
- GIL released during all long operations
- Thread safety tests (concurrent reads, write-then-read)
- Batch insert throughput benchmark

Milestone: index build time for 100K vectors under 5 minutes on a 4-core machine.

---

### Phase E — Polish, Distribution, Publication

Goal: the library is publishable and usable by anyone.

Deliverables:
- Full Python type stubs (.pyi)
- Cross-platform wheel CI (cibuildwheel, all 5 platforms)
- File format specification documented
- API reference documentation
- Tuning guide
- README with benchmarks vs hnswlib and ChromaDB
- PyPI publication
- Integration test with a real consumer application as the native_cpp backend
- End-to-end retrieval test using rixdb backend on a real codebase

Milestone: `pip install rixdb` works on all target platforms. End-to-end retrieval tested on a real codebase.

---

### Phase F — Advanced Features (Post-Publication)

AVX-512 optimized kernels. Scalar quantization (int8 vectors for 4× memory reduction). Filtered search improvements (pre-filter instead of post-filter). Optional compression for string pool. Windows ARM64 support.

---

## 23. Constraints, Trade-offs & Known Limits

### Fundamental Constraints

HNSW is an approximate algorithm. Recall is not 1.0. The default parameters are calibrated for Recall@10 ≥ 0.95, which is appropriate for code retrieval. For applications requiring exact nearest neighbor, brute force is the only correct approach.

HNSW indices are expensive to resize the dimensionality of. Once an index is created with dim=768, all vectors must be 768-dimensional. Changing dimensionality requires rebuilding from scratch.

The single-writer constraint means rixdb is not suitable for multi-process concurrent write applications. It is designed for single-process use — one Python interpreter, one index object, one writer at a time.

Large indices require proportional disk space. A 500K vector index at 768 dimensions uses approximately 1.5GB for the vector data alone (500K × 768 × 4 bytes). Metadata and graph add roughly 30–50% overhead.

### Trade-offs Table

| Decision | Trade-off Made | Alternative Considered |
|---|---|---|
| HNSW algorithm | Best recall/speed tradeoff, well-studied | IVF (better for >10M vectors, worse recall at small scale) |
| Tombstone deletes | O(1) delete, compaction needed periodically | True graph repair (O(M×ef), complex, prone to bugs) |
| mmap persistence | Fast cold load via mmap (target: <100ms), OS manages memory | Custom memory allocator (more control, more bugs) |
| Single-writer model | Simple, safe, correct | Full concurrent writes (hnswlib approach, much harder) |
| Post-search metadata filter | Simple, O(top_k) | Pre-filter (faster when filters are selective, much harder to implement) |
| Fixed-width metadata records | O(1) lookup, simple layout | Variable-width (more flexible, harder to mmap safely) |
| pybind11 bindings | Best-in-class C++/Python interop | Cython (more manual, harder to maintain), ctypes (no C++ support) |
| scikit-build-core | Modern, well-maintained, PyPA recommended | setuptools + cmake (legacy, more boilerplate) |
| No external SIMD wrappers | Full control over kernel structure | highway / xsimd (abstracts SIMD, less control) |

### Known Limitations

Post-search metadata filtering means that if filters are highly selective (only 1% of vectors match), ef_search must be set very high to find enough matching results. A pre-filter approach would be more efficient in this case but is significantly harder to implement correctly in HNSW.

The Windows mmap implementation behaves differently from POSIX mmap in subtle ways around file growth and flush semantics. Windows requires the file mapping to be closed before the file can be resized, which means grow operations on Windows have a brief window where the mapping is closed. This is handled in persistence.cpp but adds Windows-specific code paths.

HNSW build time scales super-linearly — doubling the dataset more than doubles the build time due to the O(log n) neighbor search during insertion. For very large datasets (>1M vectors), batch construction is significantly slower than IVF-based approaches. rixdb is optimized for single-process local use (10K–500K vectors) and is not the right tool for web-scale retrieval.

---

## 24. Appendix: Key References & Quick Reference

### Essential Reading

The HNSW paper is the primary reference. Malkov and Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs," IEEE TPAMI 2020 (arXiv:1603.09320). Read this before writing a single line of HNSW code. The algorithm is described precisely enough to implement directly from the paper.

The hnswlib repository is the reference open-source implementation. Study it for practical decisions about data structure layout, the neighbor selection heuristic, and the per-node mutex approach for parallel inserts. Do not copy the code, but understand the design.

Intel Intrinsics Guide is the reference for every AVX2/AVX-512 intrinsic. Bookmark it.

The ARM NEON Programmer's Guide covers the NEON intrinsics used for the ARM path.

The pybind11 documentation covers buffer protocol (for numpy zero-copy), GIL management, and exception translation.

### Quick Reference: Key Flows

```
BUILD NEW INDEX
  rix.Index.create(dim=768, metric="cosine", path=path)
  → Creates manifest + empty hnsw + empty meta files
  → Returns open Index object

UPSERT VECTORS
  db.upsert(ids, vectors, metadata)
  → For each vector: normalize → write slot → write meta → insert HNSW
  → Replaces existing IDs silently (upsert semantics)

QUERY
  results = db.search(query_vec, top_k=8)
  → Normalize query → HNSW greedy search → filter tombstones
  → Fetch metadata → return SearchResult list

INCREMENTAL UPDATE  (application startup pattern)
  old_hashes = set(db.list_ids())
  new_hashes = scan_and_hash_changed_files()
  db.delete(old_hashes - new_hashes)
  db.upsert(new_ids, new_vectors, new_metadata)

COLD OPEN
  db = rix.Index.open(path)
  → mmap open (< 100ms) → manifest parse → registry rebuild
  → Ready for queries immediately
```

### Performance Targets Summary

> Conservative design targets — none have been measured. RixDB is an initial implementation of HNSW with conservative performance expectations. These numbers are what the design *should* achieve, not what it *will* achieve. hnswlib (written by the paper authors) achieves ~4ms P95 at 100K vectors — matching that on a first attempt is not expected. This table will be updated with real numbers after Phase B.

| Metric | Target | Condition |
|---|---|---|
| Query latency P95 | < 20ms | 100K vectors, 768 dim, ef_search=50 |
| Cold load time | < 100ms | Any index size |
| Build throughput | > 1K vectors/sec | Single thread, 768 dim |
| Recall@10 | ≥ 0.95 | Default parameters (M=16, ef_construction=200) |
| Incremental update | < 30 sec | Typical diff of < 50 changed source files |
| Compaction (100K) | < 5 min | Full rebuild of 100K vector index |