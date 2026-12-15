# Nearwise

**A vector search engine and local RAG system in C++17: HNSW, KD-Tree and brute-force indexes, measured for recall instead of only speed.**

![Benchmark view: the heuristic HNSW reaches ~100% recall while the simple variant stays lower at every latency](docs/benchmark.png)

An approximate nearest-neighbour index is only useful if it returns the *right* neighbours. Nearwise measures every index against exact ground truth and reports **recall@k**, latency, QPS and distance computations. It started from an [open-source educational project](https://github.com/perryvegehan/Your-OWN-AI). Measuring that code exposed two real problems, both fixed here: an HNSW graph that levelled off at ~63% recall on clustered data, and a KD-Tree that silently returned wrong results for cosine distance.

- **Header-only search library** (`include/nearwise/`): brute force, KD-Tree, HNSW with heuristic neighbour selection, graph repair on delete, binary persistence.
- **HTTP server**: REST API, document store, RAG pipeline on a local LLM (Ollama).
- **Benchmark CLI** and a live benchmark in the web UI.
- **22 unit tests**, which run on every Docker build.

---

## Results

20,000 vectors × 128 dimensions, 50 Gaussian clusters, 200 queries, k = 10, cosine distance, M = 16, ef_construction = 100.
Full reports: [`results/cosine_20k.md`](results/cosine_20k.md), [`results/euclidean_20k.md`](results/euclidean_20k.md).

| Index | ef | Recall@10 | Latency / query | Distances / query |
|---|---|---|---|---|
| Brute force (exact) | – | 1.000 | 3465 µs | 20,000 |
| KD-Tree, axis pruning applied to cosine | – | **0.198** | 63 µs | 116 |
| KD-Tree, corrected | – | 1.000 | 8356 µs | 20,000 |
| HNSW, simple neighbour selection | 40 | 0.820 | 221 µs | 384 |
| HNSW, simple neighbour selection | 320 | 0.894 | 527 µs | 574 |
| **HNSW, heuristic neighbour selection** | 40 | **0.989** | 233 µs | 409 |
| **HNSW, heuristic neighbour selection** | 80 | **1.000** | 294 µs | 480 |

- At 100% recall, HNSW answers **~12× faster** than brute force and computes **~40× fewer distances**.
- Deleting 10% of the index with graph repair keeps recall at **0.976**.
- The persisted 18k-node index (10 MB) **loads in 25 ms**, vs. 5.5 s to rebuild it.

---

## Findings

### 1. Simple neighbour selection wastes search effort on clustered data

Connecting each new node to its *M closest* candidates sounds right, but in clustered data those candidates all sit in the same cluster. The graph ends up with few edges *between* clusters, so a search that starts in the wrong cluster struggles to get out. Raising `ef` helps only slowly: recall is 0.842 at ef = 80, 0.894 at ef = 320, and 0.974 at ef = 1000, which costs about 2,240 distance computations per query (`./build/bench --ef 1000`).

The fix is the neighbour-selection heuristic from Malkov & Yashunin (*Efficient and robust approximate nearest neighbor search using HNSW graphs*, Algorithm 4). A candidate is accepted only if it is closer to the new node than to every neighbour already chosen. Edges spread out in different directions, the graph keeps long-range "bridges" between clusters, and recall reaches 1.000 at ef = 80 with 480 distance computations: better recall for about a fifth of the work. The same rule is used when pruning an existing node's over-full neighbour list.

For reference, the base project's own HNSW, compiled from its `main.cpp` and run on the same data and queries, levels off at 0.626 even at ef = 1000. The "simple" variant in the table is this library with the heuristic switched off, so it isolates the effect of that one change.

### 2. KD-Tree pruning is invalid for cosine distance

A KD-Tree skips a subtree when the gap along the split axis, `|q[axis] − p[axis]|`, already exceeds the current k-th best distance. That gap is a valid lower bound for Euclidean (L2) and Manhattan (L1) distance, but **not** for cosine distance, which is on a 0–2 scale unrelated to coordinate gaps. Applying the bound anyway discarded subtrees holding the true neighbours, and recall dropped to 0.198 with no error raised. Pruning is now enabled only for metrics where the bound holds (`supportsAxisPruning()`), and a regression test guards it.

The corrected KD-Tree at 128 dimensions also shows the curse of dimensionality: even with valid pruning it visits every node (see the Euclidean report), slower than a plain scan. That is the case for graph-based indexes.

### 3. Benchmarks need warm-up

The first timed pass over freshly allocated memory is dominated by page faults. In one early run this made brute force look 10× slower than it is, and HNSW look ~100× faster instead of ~10×. Every timed loop now runs untimed warm-up queries first. The web benchmark also reports the fastest of three full passes: interference from other processes only ever adds time, so the minimum is the most stable estimate (without it, a busy machine could make a higher `ef` look faster than a lower one). The command-line tool times a single pass, so run it on an idle machine.

### 4. Correctness and safety fixes

**Inherited from the base project:**

| Problem | Effect | Fix |
|---|---|---|
| JSON bodies parsed by substring search (`find("\"title\"")`) | `{"text":"title","k":"oops","title":"Real"}` returned `oops`, and `caf\u00e9` became `cafu00e9` | Recursive-descent JSON parser with UTF-8 / surrogate-pair support and a depth limit ([`src/json.hpp`](src/json.hpp)) |
| User text inserted into the page with `innerHTML` | Stored XSS: a document titled `<img onerror=…>` ran script for every viewer | The UI inserts user strings as text only, never as HTML |
| `Access-Control-Allow-Origin: *` on an API with no login | Any website open in the browser could read or delete local documents | Cross-origin requests are rejected with HTTP 403, and Docker publishes the port on `127.0.0.1` only |
| One HNSW graph built for cosine, searched with any metric | Euclidean / Manhattan results came from a graph navigable only under cosine | One graph per metric |
| Mixed embedding sizes accepted | Switching embedding models made distance code read past the end of shorter vectors | Inserts are validated against the index dimension; mismatches are rejected with HTTP 409 |
| RAG prompt told the model to fall back on "general knowledge" | Answers could be invented and look sourced | The prompt restricts the model to the retrieved sources, asks for `[n]` citations, and tells it to say when they don't contain the answer |

**Found while testing new code in this repository:**

| Problem | Effect | Fix |
|---|---|---|
| Saving deleted the old file before renaming the new one | A crash between the two steps lost all data | `MoveFileEx(REPLACE_EXISTING)` on Windows, `rename` on POSIX |
| Embedding requests timed out after 60 s | The first upload after a restart failed while the model was still loading | Timeouts sized for a cold model load; errors distinguish *unreachable*, *timed out* and Ollama's own message |
| Document previews were cut at a byte position | Hindi and other non-Latin text was split mid-character, producing invalid UTF-8 | Previews are cut on a character boundary |

---

## Architecture

```
 web/index.html ── single-file UI: Explore · Documents · Ask · Benchmark
        │  REST / JSON (/api/...)
 src/server.cpp ─── routes, config, static files (cpp-httplib)
   ├── demo_index.hpp      24 demo items, all three indexes, one HNSW per metric
   ├── document_store.hpp  chunks + HNSW, all-or-nothing inserts, atomic persistence
   ├── ollama_client.hpp   embeddings (nomic-embed-text) and generation (llama3.2)
   ├── text.hpp            tokenizer, overlapping chunker, deterministic demo embedder
   └── json.hpp            parser + writer
        │
 include/nearwise/ ── header-only library, no dependencies
   core.hpp  brute_force.hpp  kd_tree.hpp  hnsw.hpp  serialize.hpp  eval.hpp
        ▲                         ▲
 bench/bench.cpp           tests/tests.cpp
```

### Design decisions

- **The library knows nothing about HTTP.** The indexes live in `include/nearwise/` and are shared by the server, the benchmark and the tests, so the numbers in this README come from the same code the server runs.
- **Crash-safe persistence.** Chunks, embeddings and the *complete* HNSW graph (layers and adjacency lists) go to a versioned binary file. It is written to `<file>.tmp` and atomically swapped in, so a crash of the server mid-save leaves the previous file intact. (It does not `fsync`, so a power cut can still lose the latest save.) Loading restores the graph directly instead of re-inserting every vector.
- **Graph repair on delete.** Removing a node rewires every node that pointed to it, using the deleted node's neighbours as replacement candidates, which keeps the graph well connected (recall stays at 0.976 after deleting 10%).
- **All-or-nothing document insert.** Every chunk is embedded before any is stored, so an embedding failure mid-upload never leaves a half-indexed document.
- **Server-side demo embeddings.** Demo items and queries go through the same deterministic embedder (hashed bag-of-words over topic vocabularies), so the Explore view works without a model and gives the same picture every time.
- **Distance computations as the cost metric.** Wall-clock time depends on the machine, but distances per query doesn't, which makes index comparisons portable.
- **Local by default.** There is no login, so the server binds to `127.0.0.1` unless told otherwise, Docker publishes the port on `127.0.0.1` only, cross-origin browser requests are rejected, and request bodies are capped at 8 MB.

---

## Quick start

### Docker (recommended)

```bash
docker compose up --build            # → http://localhost:8080
# or, without Compose:
docker build -t nearwise . && docker run -p 127.0.0.1:8080:8080 -v nearwise-data:/data nearwise
```

The image build compiles everything and **runs the unit tests**; a failing test fails the build. The Explore and Benchmark views work immediately. Documents and Ask need [Ollama](https://ollama.com) on the host:

```bash
ollama pull nomic-embed-text && ollama pull llama3.2
```

### Native build (CMake)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure      # unit tests
./build/nearwise_server                       # run from the repository root (serves ./web)
```

On Windows, MSYS2 UCRT64 or Visual Studio both work. Winsock is linked automatically.

| Environment variable | Default | Purpose |
|---|---|---|
| `NEARWISE_HOST` | `127.0.0.1` | Bind address (`0.0.0.0` in Docker) |
| `NEARWISE_PORT` | `8080` | Port |
| `NEARWISE_DATA` | `nearwise_docs.bin` | Persistence file |
| `NEARWISE_WEB` | `web` | Directory served as the UI |
| `OLLAMA_HOST` | `127.0.0.1:11434` | Ollama address |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `OLLAMA_GEN_MODEL` | `llama3.2` | Generation model (`llama3.2:1b` is faster on a CPU) |

---

## Testing

`tests/tests.cpp` has 22 tests with no framework dependency:

- **Metrics:** known values; cosine of a zero vector is defined.
- **KD-Tree:** exact for every metric, plus a regression test showing that cosine pruning loses neighbours.
- **HNSW:**
  - the heuristic beats simple selection at equal and larger `ef` (prints the measured recall);
  - tiny and empty graphs work;
  - after deleting 25% of nodes, no deleted id is returned and recall stays ≥ 0.9;
  - re-inserting an id replaces it;
  - save/load round-trips with identical results, and a corrupt file is rejected;
  - graph statistics count each link once.
- **JSON:** nested values, escapes, `\u` escapes and surrogate pairs; a value equal to a key name; 11 kinds of malformed input are rejected, and so is 1000-level nesting (the limit is 64); writer round-trips.
- **Text:** chunk overlap and coverage; previews never split a UTF-8 character; the demo embedder is deterministic, unit-length and groups topics.
- **Document store:**
  - mixed dimensions are rejected atomically;
  - persistence round-trips, including overwriting an existing file;
  - a corrupt file leaves the store untouched.

---

## Benchmarking

```bash
./build/bench --n 20000 --dim 128 --metric cosine           # ~25 s, prints Markdown tables
./build/bench --n 50000 --dim 256 --ef 20,40,80 --csv out.csv
./build/bench --help
```

Each run:
1. generates clustered Gaussian data (closer to real embeddings than uniform noise),
2. computes exact top-k with brute force as ground truth,
3. measures the KD-Tree and both HNSW variants across an `ef` sweep,
4. deletes 10% of the vectors and re-measures recall,
5. saves the index, loads it back and checks the results match.

The same sweep runs in the UI's **Benchmark** view (`GET /api/bench/recall`).

---

## Web UI

![Explore view: query results and their position in a PCA projection of the demo space](docs/explore.png)

![Ask view: an answer from llama3.2 with the source it was retrieved from](docs/ask.png)

| View | What it does |
|---|---|
| **Explore** | Search 24 demo items with any index and metric. A PCA projection labels each topic and numbers the hits by rank; hovering a result highlights its point. Also shows per-index timing and HNSW layer stats. |
| **Documents** | Paste text or drop a `.txt` / `.md` file. A live estimate shows how many chunks it will become (250 words, 30 overlap). Documents are listed as documents, not raw chunks, and can be expanded or deleted as a whole. |
| **Ask** | RAG: the question is embedded, HNSW retrieves the top-k chunks, and the model answers from them. Sources are always listed, and any `[n]` citations in the answer link to them. Each answer shows where the time went (embedding, HNSW search, generation), and earlier answers stay on the page. |
| **Benchmark** | Live recall@10 vs. latency sweep for both HNSW variants, with summary tiles, hover tooltips and a data table |

Light and dark themes are both supported, and the layout works down to phone width. Topics are encoded by colour *and* marker shape, and the chart palette is validated for colour-vision deficiencies. Press <kbd>/</kbd> to jump to search.

---

## REST API

All responses are JSON; errors are `{"error": "..."}` with a matching HTTP status (400, 403, 404, 409, 429, 502, 503).

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/status` | Ollama availability, models, index sizes |
| `GET` | `/api/demo/items` | List demo items with embeddings |
| `POST` | `/api/demo/items` | Add `{"text", "category"}`; embedded server-side → `201` |
| `DELETE` | `/api/demo/items/:id` | Delete → `204` |
| `GET` | `/api/demo/search?q=…&k=5&metric=cosine&algo=hnsw` | k-NN (`hnsw` / `kdtree` / `bruteforce`); `v=f1,…` accepts a raw vector |
| `GET` | `/api/demo/timing?q=…` | Median latency of all three indexes |
| `GET` | `/api/demo/graph?metric=cosine` | HNSW nodes and edges per layer |
| `GET` | `/api/bench/recall?n=5000&dim=64&metric=cosine` | Recall/latency sweep, simple vs. heuristic (n ≤ 20000, dim ≤ 256) |
| `POST` | `/api/docs` | Chunk, embed and index `{"title", "text"}` → `201` |
| `GET` | `/api/docs` | List chunks |
| `DELETE` | `/api/docs/:id` | Delete a chunk → `204` |
| `POST` | `/api/ask` | RAG answer for `{"question", "k"}` with its sources |

```bash
curl "localhost:8080/api/demo/search?q=jazz+piano&k=3&algo=kdtree&metric=euclidean"
curl -X POST localhost:8080/api/ask -H "Content-Type: application/json" \
     -d '{"question":"How does HNSW choose neighbours?","k":3}'
```

---

## Limitations and next steps

- **Delete is O(N).** It scans every node to find back-links. A reverse-edge index would make it O(degree).
- **No SIMD.** Distances are scalar loops behind `std::function`. AVX2 kernels and a flat contiguous vector store would cut latency several-fold.
- **One lock per index.** Queries are serialized, so a reader–writer lock would allow concurrent searches.
- **Synthetic benchmark data.** Gaussian clusters approximate real embeddings. Running on standard ANN datasets (SIFT1M, GloVe) is the next validation step.
- **Answers depend on the model.** `llama3.2` (3B) sometimes skips citations or misreads a source, so the UI always shows the retrieved text next to the answer. A larger model is the simplest improvement.
- **No authentication.** It is meant to run on one machine. Exposing it on a network would need a login first.
- **The demo embedder is a toy.** It's fine for visualising index behaviour, but it isn't a semantic model; Documents and Ask use real embeddings.

---

## Project structure

```
├── include/nearwise/     header-only search library
├── src/                  server, document store, Ollama client, JSON, text utilities
├── bench/                benchmark CLI
├── tests/                unit tests
├── web/                  single-file UI
├── results/              saved benchmark reports (Markdown + CSV)
├── docs/                 screenshots
├── third_party/          cpp-httplib (MIT)
├── CMakeLists.txt, Dockerfile, docker-compose.yml
```

---

## License

MIT. See [LICENSE](LICENSE).

Builds on [perryvegehan/Your-OWN-AI](https://github.com/perryvegehan/Your-OWN-AI) (MIT). Uses [cpp-httplib](https://github.com/yhirose/cpp-httplib) (MIT).
