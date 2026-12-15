# Nearwise benchmark

n=20000  dim=128  queries=200  k=10  metric=cosine  clusters=50  M=16  ef_construction=100

## Search quality vs speed (recall@10)

| Index                           | Param    | Recall  | Latency us | QPS       | Dist/query |
|---------------------------------|----------|---------|------------|-----------|------------|
| Brute force (exact)             | -        |   1.000 |     3464.9 |       289 |      20000 |
| KD-Tree (cosine, pruned)        | -        |   0.198 |       62.9 |     15907 |        116 |
| KD-Tree (cosine, exact)         | -        |   1.000 |     8355.9 |       120 |      20000 |
| HNSW simple                     | ef=10    |   0.690 |      117.4 |      8517 |        236 |
| HNSW simple                     | ef=20    |   0.773 |      159.5 |      6268 |        305 |
| HNSW simple                     | ef=40    |   0.820 |      221.0 |      4525 |        384 |
| HNSW simple                     | ef=80    |   0.842 |      292.9 |      3414 |        452 |
| HNSW simple                     | ef=160   |   0.856 |      382.2 |      2616 |        504 |
| HNSW simple                     | ef=320   |   0.894 |      527.3 |      1897 |        574 |
| HNSW heuristic                  | ef=10    |   0.808 |      122.9 |      8138 |        244 |
| HNSW heuristic                  | ef=20    |   0.938 |      169.8 |      5890 |        322 |
| HNSW heuristic                  | ef=40    |   0.989 |      233.3 |      4287 |        409 |
| HNSW heuristic                  | ef=80    |   1.000 |      294.4 |      3397 |        480 |
| HNSW heuristic                  | ef=160   |   1.000 |      374.5 |      2670 |        539 |
| HNSW heuristic                  | ef=320   |   1.000 |      505.6 |      1978 |        620 |

## Build time

- HNSW simple: 4.93 s (4055 inserts/s)
- HNSW heuristic: 5.48 s (3649 inserts/s)

## Deletion with graph repair

Deleted 2000 vectors in 3.94 s. Recall@10 afterwards (ef=40): 0.976

## Persistence

Saved 18000 nodes (10.1 MB) in 0.038 s, loaded in 0.025 s (vs 5.48 s to rebuild). Loaded index returns identical results: YES

CSV written to results/cosine_20k.csv
