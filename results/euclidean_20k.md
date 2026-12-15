# Nearwise benchmark

n=20000  dim=128  queries=200  k=10  metric=euclidean  clusters=50  M=16  ef_construction=100

## Search quality vs speed (recall@10)

| Index                           | Param    | Recall  | Latency us | QPS       | Dist/query |
|---------------------------------|----------|---------|------------|-----------|------------|
| Brute force (exact)             | -        |   1.000 |     2636.7 |       379 |      20000 |
| KD-Tree                         | -        |   1.000 |     6347.8 |       158 |      20000 |
| HNSW simple                     | ef=10    |   0.676 |      106.0 |      9435 |        248 |
| HNSW simple                     | ef=20    |   0.780 |      150.9 |      6626 |        327 |
| HNSW simple                     | ef=40    |   0.839 |      208.3 |      4802 |        408 |
| HNSW simple                     | ef=80    |   0.866 |      294.7 |      3394 |        472 |
| HNSW simple                     | ef=160   |   0.882 |      363.2 |      2753 |        544 |
| HNSW simple                     | ef=320   |   0.906 |      516.6 |      1936 |        639 |
| HNSW heuristic                  | ef=10    |   0.790 |      118.7 |      8423 |        252 |
| HNSW heuristic                  | ef=20    |   0.921 |      152.8 |      6546 |        330 |
| HNSW heuristic                  | ef=40    |   0.989 |      221.4 |      4516 |        415 |
| HNSW heuristic                  | ef=80    |   0.999 |      261.2 |      3828 |        480 |
| HNSW heuristic                  | ef=160   |   1.000 |      340.9 |      2934 |        528 |
| HNSW heuristic                  | ef=320   |   1.000 |      445.9 |      2243 |        586 |

## Build time

- HNSW simple: 4.56 s (4389 inserts/s)
- HNSW heuristic: 4.59 s (4361 inserts/s)

## Deletion with graph repair

Deleted 2000 vectors in 3.67 s. Recall@10 afterwards (ef=40): 0.977

## Persistence

Saved 18000 nodes (10.0 MB) in 0.061 s, loaded in 0.024 s (vs 4.59 s to rebuild). Loaded index returns identical results: YES

CSV written to results/euclidean_20k.csv
