// Nearwise: header-only vector search library.
//
//   BruteForce  exact linear scan (ground truth)
//   KDTree      exact, axis-aligned partitioning (L1/L2 pruning)
//   HNSW        approximate graph index with heuristic neighbour selection
//   eval::      synthetic data, recall@k, ef sweeps
#pragma once
#include "core.hpp"
#include "serialize.hpp"
#include "brute_force.hpp"
#include "kd_tree.hpp"
#include "hnsw.hpp"
#include "eval.hpp"
