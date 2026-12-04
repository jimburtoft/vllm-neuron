# SPDX-License-Identifier: Apache-2.0
"""Exhaustive topology grid tests for NeuronNixlConnectorWorker.

Tests all 24 topology cases × 2 decode ranks against HARDCODED ground truth
derived by hand from the rank layout formulas. The expected values are NOT
computed by the same algorithm as the production code — they are independent
assertions that will catch regressions.

Test block counts:
  - KV_SPLIT (seq_ratio=0.5): 8 remote blocks, 4 local blocks
  - KV_MERGE (seq_ratio=2):   4 remote blocks, 8 local blocks
  - KV_MATCH (seq_ratio=1):   4 remote blocks, 4 local blocks

num_kv_heads = 8 (fixed across all cases)
Head dim sharding options:
  Option a: D_TP / D_DCP > P_TP / P_DCP
    sub 1: num_kv_heads / (D_TP / D_DCP) >= 1 && num_kv_heads / (P_TP / P_DCP) >= 1
    sub 2: num_kv_heads / (D_TP / D_DCP) < 1  && num_kv_heads / (P_TP / P_DCP) < 1
    sub 3: num_kv_heads / (D_TP / D_DCP) < 1  && num_kv_heads / (P_TP / P_DCP) >= 1

  Option b: D_TP / D_DCP < P_TP / P_DCP
    sub 1: num_kv_heads / (D_TP / D_DCP) >= 1 && num_kv_heads / (P_TP / P_DCP) >= 1
    sub 2: num_kv_heads / (D_TP / D_DCP) < 1  && num_kv_heads / (P_TP / P_DCP) < 1
    sub 3: num_kv_heads / (D_TP / D_DCP) >= 1 && num_kv_heads / (P_TP / P_DCP) < 1

  Option c: D_TP / D_DCP == P_TP / P_DCP
    sub 1: num_kv_heads / (D_TP / D_DCP) >= 1 && num_kv_heads / (P_TP / P_DCP) >= 1
    sub 2: num_kv_heads / (D_TP / D_DCP) < 1  && num_kv_heads / (P_TP / P_DCP) < 1

Formula:
  kv_per_rank = num_kv_heads / attn_tp  if num_kv_heads >= attn_tp, else 1
  head_ratio  = P_kv_per_rank / D_kv_per_rank

  Option for KV sharding | Option for head dim sharding | P_TP | P_DCP | D_TP | D_DCP | derived head_ratio | ground_truth
  -----------------------+------------------------------+------+-------+------+-------+--------------------+-------------
  D_DCP > P_DCP          | a-1                          |   4  |   2   |  16  |   4   | 2.0 | D rank 0 ← P rank 0, 1st 1/2 blks (interleave), 1st 1/2 heads; D rank 1 ← P rank 1, 1st 1/2 blks (interleave), 1st 1/2 heads
  D_DCP > P_DCP          | a-2                          |  32  |   2   | 128  |   4   | 1.0 | D rank 0 ← P rank 0, 1st 1/2 blks (interleave); D rank 1 ← P rank 1, 1st 1/2 blks (interleave)
  D_DCP > P_DCP          | a-3                          |   8  |   2   |  64  |   4   | 2.0 | D rank 0 ← P rank 0, 1st 1/2 blks (interleave), 1st 1/2 heads; D rank 1 ← P rank 1, 1st 1/2 blks (interleave), 1st 1/2 heads
  D_DCP > P_DCP          | b-1                          |   4  |   2   |   4  |   4   | 0.5 | D rank 0 ← P ranks 0,2 (2 head groups), 1st 1/2 blks (interleave); D rank 1 ← P ranks 1,3 (2 head groups), 1st 1/2 blks (interleave)
  D_DCP > P_DCP          | b-2                          |  64  |   2   |  64  |   4   | 1.0 | D rank 0 ← P rank 0, 1st 1/2 blks (interleave); D rank 1 ← P rank 1, 1st 1/2 blks (interleave)
  D_DCP > P_DCP          | b-3                          |  32  |   2   |  16  |   4   | 0.5 | D rank 0 ← P ranks 0,4 (2 head groups), 1st 1/2 blks (interleave); D rank 1 ← P ranks 1,5 (2 head groups), 1st 1/2 blks (interleave)
  D_DCP > P_DCP          | c-1                          |   4  |   2   |   8  |   4   | 1.0 | D rank 0 ← P rank 0, 1st 1/2 blks (interleave); D rank 1 ← P rank 1, 1st 1/2 blks (interleave)
  D_DCP > P_DCP          | c-2                          |  32  |   2   |  64  |   4   | 1.0 | D rank 0 ← P rank 0, 1st 1/2 blks (interleave); D rank 1 ← P rank 1, 1st 1/2 blks (interleave)
  -----------------------+------------------------------+------+-------+------+-------+--------------------+-------------
  P_DCP > D_DCP          | a-1                          |  16  |   4   |  16  |   2   | 2.0 | D rank 0 ← P ranks 0,2 (DCP 0,2), all blks, 1st 1/2 heads; D rank 1 ← P ranks 1,3 (DCP 1,3), all blks, 1st 1/2 heads
  P_DCP > D_DCP          | a-2                          |  64  |   4   |  64  |   2   | 1.0 | D rank 0 ← P ranks 0,2 (DCP 0,2), all blks; D rank 1 ← P ranks 1,3 (DCP 1,3), all blks
  P_DCP > D_DCP          | a-3                          |  16  |   4   |  32  |   2   | 2.0 | D rank 0 ← P ranks 0,2 (DCP 0,2), all blks, 1st 1/2 heads; D rank 1 ← P ranks 1,3 (DCP 1,3), all blks, 1st 1/2 heads
  P_DCP > D_DCP          | b-1                          |  16  |   4   |   4  |   2   | 0.5 | D rank 0 ← P ranks 0,4,2,6 (DCP 0,2 × 2 head groups), all blks; D rank 1 ← P ranks 1,5,3,7 (DCP 1,3 × 2 head groups), all blks
  P_DCP > D_DCP          | b-2                          | 128  |   4   |  32  |   2   | 1.0 | D rank 0 ← P ranks 0,2 (DCP 0,2), all blks; D rank 1 ← P ranks 1,3 (DCP 1,3), all blks
  P_DCP > D_DCP          | b-3                          |  64  |   4   |   4  |   2   | 0.25 | D rank 0 ← P ranks 0,8,16,24,2,10,18,26 (DCP 0,2 × 4 head groups), all blks; D rank 1 ← P ranks 1,9,17,25,3,11,19,27 (DCP 1,3 × 4 head groups), all blks
  P_DCP > D_DCP          | c-1                          |   8  |   4   |   4  |   2   | 1.0 | D rank 0 ← P ranks 0,2 (DCP 0,2), all blks; D rank 1 ← P ranks 1,3 (DCP 1,3), all blks
  P_DCP > D_DCP          | c-2                          |  64  |   4   |  32  |   2   | 1.0 | D rank 0 ← P ranks 0,2 (DCP 0,2), all blks; D rank 1 ← P ranks 1,3 (DCP 1,3), all blks
  -----------------------+------------------------------+------+-------+------+-------+--------------------+-------------
  P_DCP == D_DCP         | a-1                          |   8  |   4   |  16  |   4   | 2.0 | D rank 0 ← P rank 0, all blks, 1st 1/2 heads; D rank 1 ← P rank 1, all blks, 1st 1/2 heads
  P_DCP == D_DCP         | a-2                          |  64  |   4   | 128  |   4   | 1.0 | D rank 0 ← P rank 0, all blks; D rank 1 ← P rank 1, all blks
  P_DCP == D_DCP         | a-3                          |  16  |   4   |  64  |   4   | 2.0 | D rank 0 ← P rank 0, all blks, 1st 1/2 heads; D rank 1 ← P rank 1, all blks, 1st 1/2 heads
  P_DCP == D_DCP         | b-1                          |  16  |   4   |   8  |   4   | 0.5 | D rank 0 ← P ranks 0,4 (2 head groups), all blks; D rank 1 ← P ranks 1,5 (2 head groups), all blks
  P_DCP == D_DCP         | b-2                          | 128  |   4   |  64  |   4   | 1.0 | D rank 0 ← P rank 0, all blks; D rank 1 ← P rank 1, all blks
  P_DCP == D_DCP         | b-3                          |  64  |   4   |  16  |   4   | 0.5 | D rank 0 ← P ranks 0,8 (2 head groups), all blks; D rank 1 ← P ranks 1,9 (2 head groups), all blks
  P_DCP == D_DCP         | c-1                          |  16  |   4   |  16  |   4   | 1.0 | D rank 0 ← P rank 0, all blks; D rank 1 ← P rank 1, all blks
  P_DCP == D_DCP         | c-2                          |  64  |   4   |  64  |   4   | 1.0 | D rank 0 ← P rank 0, all blks; D rank 1 ← P rank 1, all blks
"""

import pytest
from collections import defaultdict
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import MagicMock


NUM_KV_HEADS = 8
HEAD_DIM = 128
BLOCK_SIZE = 16
NUM_BLOCKS = 64


# ═══════════════════════════════════════════════════════════════════════════
# Hardcoded ground truth for all 24 × 2 = 48 cases
#
# Key: (test_id, d_tp_rank) — which topology case and which decode TP rank
# Value: list of expected _read_blocks calls
#
# Each call is a tuple:
#   (remote_rank, remote_block_ids, local_block_ids, uses_split_handle)
#
#   remote_rank      — which prefill TP rank to read from
#   remote_block_ids — [[blk_ids]] blocks to read from that P rank (nested
#                      list because _read_blocks API takes one list per layer)
#   local_block_ids  — [[blk_ids]] local blocks to write into
#   uses_split_handle — True if this read uses an integer inverse (split) local
#                       handle (hr < 1); False if it uses the
#                       standard "local_handle_matched" (hr >= 1)
#
# Derivation formulas:
#   D_DCP_rank = d_rank % D_DCP
#   D_num_kv_replica = max(1, (D_TP//D_DCP) // 8)
#   D_kv_head_rank = d_rank // (D_DCP * D_num_kv_replica)
#   P_num_kv_replica = max(1, (P_TP//P_DCP) // 8)
#   P_rank = p_kv_head_rank * (P_DCP * P_num_kv_replica) + p_dcp_rank
#     (decode-matched full-TP layout: kv_head outer, dcp_rank inner;
#      replica 0 chosen. For P_DCP==1 this is p_kv_head_rank * P_num_kv_replica.)
# ═══════════════════════════════════════════════════════════════════════════

# fmt: off
GROUND_TRUTH = {
    # ─── KV_SPLIT (seq_ratio=0.5) ───
    # kv_split-a1: P_TP=4, P_DCP=2, D_TP=16, D_DCP=4, hr=2.0
    #   P_num_kv_replica=1; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_split-a1", 0): [
        (0, [[0, 2, 4, 6]], [[100, 101, 102, 103]], False),
    ],
    ("kv_split-a1", 1): [
        (1, [[0, 2, 4, 6]], [[100, 101, 102, 103]], False),
    ],
    # kv_split-a2: P_TP=32, P_DCP=2, D_TP=128, D_DCP=4, hr=1.0
    #   P_num_kv_replica=2; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_split-a2", 0): [
        (0, [[0, 2, 4, 6]], [[100, 101, 102, 103]], False),
    ],
    ("kv_split-a2", 1): [
        (1, [[0, 2, 4, 6]], [[100, 101, 102, 103]], False),
    ],
    # kv_split-a3: P_TP=8, P_DCP=2, D_TP=64, D_DCP=4, hr=2.0
    #   P_num_kv_replica=1; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_split-a3", 0): [
        (0, [[0, 2, 4, 6]], [[100, 101, 102, 103]], False),
    ],
    ("kv_split-a3", 1): [
        (1, [[0, 2, 4, 6]], [[100, 101, 102, 103]], False),
    ],
    # kv_split-b1: P_TP=4, P_DCP=2, D_TP=4, D_DCP=4, hr=0.5
    #   P_num_kv_replica=1; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_split-b1", 0): [
        (0, [[0, 2, 4, 6]], [[100, 101, 102, 103]], True),
        (2, [[0, 2, 4, 6]], [[100, 101, 102, 103]], True),
    ],
    ("kv_split-b1", 1): [
        (1, [[0, 2, 4, 6]], [[100, 101, 102, 103]], True),
        (3, [[0, 2, 4, 6]], [[100, 101, 102, 103]], True),
    ],
    # kv_split-b2: P_TP=64, P_DCP=2, D_TP=64, D_DCP=4, hr=1.0
    #   P_num_kv_replica=4; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_split-b2", 0): [
        (0, [[0, 2, 4, 6]], [[100, 101, 102, 103]], False),
    ],
    ("kv_split-b2", 1): [
        (1, [[0, 2, 4, 6]], [[100, 101, 102, 103]], False),
    ],
    # kv_split-b3: P_TP=32, P_DCP=2, D_TP=16, D_DCP=4, hr=0.5
    #   P_num_kv_replica=2; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_split-b3", 0): [
        (0, [[0, 2, 4, 6]], [[100, 101, 102, 103]], True),
        (4, [[0, 2, 4, 6]], [[100, 101, 102, 103]], True),
    ],
    ("kv_split-b3", 1): [
        (1, [[0, 2, 4, 6]], [[100, 101, 102, 103]], True),
        (5, [[0, 2, 4, 6]], [[100, 101, 102, 103]], True),
    ],
    # kv_split-c1: P_TP=4, P_DCP=2, D_TP=8, D_DCP=4, hr=1.0
    #   P_num_kv_replica=1; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_split-c1", 0): [
        (0, [[0, 2, 4, 6]], [[100, 101, 102, 103]], False),
    ],
    ("kv_split-c1", 1): [
        (1, [[0, 2, 4, 6]], [[100, 101, 102, 103]], False),
    ],
    # kv_split-c2: P_TP=32, P_DCP=2, D_TP=64, D_DCP=4, hr=1.0
    #   P_num_kv_replica=2; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_split-c2", 0): [
        (0, [[0, 2, 4, 6]], [[100, 101, 102, 103]], False),
    ],
    ("kv_split-c2", 1): [
        (1, [[0, 2, 4, 6]], [[100, 101, 102, 103]], False),
    ],
    # ─── KV_MERGE (seq_ratio=2) ───
    # kv_merge-a1: P_TP=16, P_DCP=4, D_TP=16, D_DCP=2, hr=2.0
    #   P_num_kv_replica=1; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_merge-a1", 0): [
        (0, [[0, 1, 2, 3]], [[100, 102, 104, 106]], False),
        (2, [[0, 1, 2, 3]], [[101, 103, 105, 107]], False),
    ],
    ("kv_merge-a1", 1): [
        (1, [[0, 1, 2, 3]], [[100, 102, 104, 106]], False),
        (3, [[0, 1, 2, 3]], [[101, 103, 105, 107]], False),
    ],
    # kv_merge-a2: P_TP=64, P_DCP=4, D_TP=64, D_DCP=2, hr=1.0
    #   P_num_kv_replica=2; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_merge-a2", 0): [
        (0, [[0, 1, 2, 3]], [[100, 102, 104, 106]], False),
        (2, [[0, 1, 2, 3]], [[101, 103, 105, 107]], False),
    ],
    ("kv_merge-a2", 1): [
        (1, [[0, 1, 2, 3]], [[100, 102, 104, 106]], False),
        (3, [[0, 1, 2, 3]], [[101, 103, 105, 107]], False),
    ],
    # kv_merge-a3: P_TP=16, P_DCP=4, D_TP=32, D_DCP=2, hr=2.0
    #   P_num_kv_replica=1; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_merge-a3", 0): [
        (0, [[0, 1, 2, 3]], [[100, 102, 104, 106]], False),
        (2, [[0, 1, 2, 3]], [[101, 103, 105, 107]], False),
    ],
    ("kv_merge-a3", 1): [
        (1, [[0, 1, 2, 3]], [[100, 102, 104, 106]], False),
        (3, [[0, 1, 2, 3]], [[101, 103, 105, 107]], False),
    ],
    # kv_merge-b1: P_TP=16, P_DCP=4, D_TP=4, D_DCP=2, hr=0.5
    #   P_num_kv_replica=1; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_merge-b1", 0): [
        (0, [[0, 1, 2, 3]], [[100, 102, 104, 106]], True),
        (4, [[0, 1, 2, 3]], [[100, 102, 104, 106]], True),
        (2, [[0, 1, 2, 3]], [[101, 103, 105, 107]], True),
        (6, [[0, 1, 2, 3]], [[101, 103, 105, 107]], True),
    ],
    ("kv_merge-b1", 1): [
        (1, [[0, 1, 2, 3]], [[100, 102, 104, 106]], True),
        (5, [[0, 1, 2, 3]], [[100, 102, 104, 106]], True),
        (3, [[0, 1, 2, 3]], [[101, 103, 105, 107]], True),
        (7, [[0, 1, 2, 3]], [[101, 103, 105, 107]], True),
    ],
    # kv_merge-b2: P_TP=128, P_DCP=4, D_TP=32, D_DCP=2, hr=1.0
    #   P_num_kv_replica=4; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_merge-b2", 0): [
        (0, [[0, 1, 2, 3]], [[100, 102, 104, 106]], False),
        (2, [[0, 1, 2, 3]], [[101, 103, 105, 107]], False),
    ],
    ("kv_merge-b2", 1): [
        (1, [[0, 1, 2, 3]], [[100, 102, 104, 106]], False),
        (3, [[0, 1, 2, 3]], [[101, 103, 105, 107]], False),
    ],
    # kv_merge-b3: P_TP=64, P_DCP=4, D_TP=4, D_DCP=2, hr=0.25
    #   P_num_kv_replica=2; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_merge-b3", 0): [
        (0, [[0, 1, 2, 3]], [[100, 102, 104, 106]], True),
        (8, [[0, 1, 2, 3]], [[100, 102, 104, 106]], True),
        (16, [[0, 1, 2, 3]], [[100, 102, 104, 106]], True),
        (24, [[0, 1, 2, 3]], [[100, 102, 104, 106]], True),
        (2, [[0, 1, 2, 3]], [[101, 103, 105, 107]], True),
        (10, [[0, 1, 2, 3]], [[101, 103, 105, 107]], True),
        (18, [[0, 1, 2, 3]], [[101, 103, 105, 107]], True),
        (26, [[0, 1, 2, 3]], [[101, 103, 105, 107]], True),
    ],
    ("kv_merge-b3", 1): [
        (1, [[0, 1, 2, 3]], [[100, 102, 104, 106]], True),
        (9, [[0, 1, 2, 3]], [[100, 102, 104, 106]], True),
        (17, [[0, 1, 2, 3]], [[100, 102, 104, 106]], True),
        (25, [[0, 1, 2, 3]], [[100, 102, 104, 106]], True),
        (3, [[0, 1, 2, 3]], [[101, 103, 105, 107]], True),
        (11, [[0, 1, 2, 3]], [[101, 103, 105, 107]], True),
        (19, [[0, 1, 2, 3]], [[101, 103, 105, 107]], True),
        (27, [[0, 1, 2, 3]], [[101, 103, 105, 107]], True),
    ],
    # kv_merge-c1: P_TP=8, P_DCP=4, D_TP=4, D_DCP=2, hr=1.0
    #   P_num_kv_replica=1; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_merge-c1", 0): [
        (0, [[0, 1, 2, 3]], [[100, 102, 104, 106]], False),
        (2, [[0, 1, 2, 3]], [[101, 103, 105, 107]], False),
    ],
    ("kv_merge-c1", 1): [
        (1, [[0, 1, 2, 3]], [[100, 102, 104, 106]], False),
        (3, [[0, 1, 2, 3]], [[101, 103, 105, 107]], False),
    ],
    # kv_merge-c2: P_TP=64, P_DCP=4, D_TP=32, D_DCP=2, hr=1.0
    #   P_num_kv_replica=2; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_merge-c2", 0): [
        (0, [[0, 1, 2, 3]], [[100, 102, 104, 106]], False),
        (2, [[0, 1, 2, 3]], [[101, 103, 105, 107]], False),
    ],
    ("kv_merge-c2", 1): [
        (1, [[0, 1, 2, 3]], [[100, 102, 104, 106]], False),
        (3, [[0, 1, 2, 3]], [[101, 103, 105, 107]], False),
    ],
    # ─── KV_MATCH (seq_ratio=1) ───
    # kv_match-a1: P_TP=8, P_DCP=4, D_TP=16, D_DCP=4, hr=2.0
    #   P_num_kv_replica=1; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_match-a1", 0): [
        (0, [[0, 1, 2, 3]], [[100, 101, 102, 103]], False),
    ],
    ("kv_match-a1", 1): [
        (1, [[0, 1, 2, 3]], [[100, 101, 102, 103]], False),
    ],
    # kv_match-a2: P_TP=64, P_DCP=4, D_TP=128, D_DCP=4, hr=1.0
    #   P_num_kv_replica=2; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_match-a2", 0): [
        (0, [[0, 1, 2, 3]], [[100, 101, 102, 103]], False),
    ],
    ("kv_match-a2", 1): [
        (1, [[0, 1, 2, 3]], [[100, 101, 102, 103]], False),
    ],
    # kv_match-a3: P_TP=16, P_DCP=4, D_TP=64, D_DCP=4, hr=2.0
    #   P_num_kv_replica=1; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_match-a3", 0): [
        (0, [[0, 1, 2, 3]], [[100, 101, 102, 103]], False),
    ],
    ("kv_match-a3", 1): [
        (1, [[0, 1, 2, 3]], [[100, 101, 102, 103]], False),
    ],
    # kv_match-b1: P_TP=16, P_DCP=4, D_TP=8, D_DCP=4, hr=0.5
    #   P_num_kv_replica=1; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_match-b1", 0): [
        (0, [[0, 1, 2, 3]], [[100, 101, 102, 103]], True),
        (4, [[0, 1, 2, 3]], [[100, 101, 102, 103]], True),
    ],
    ("kv_match-b1", 1): [
        (1, [[0, 1, 2, 3]], [[100, 101, 102, 103]], True),
        (5, [[0, 1, 2, 3]], [[100, 101, 102, 103]], True),
    ],
    # kv_match-b2: P_TP=128, P_DCP=4, D_TP=64, D_DCP=4, hr=1.0
    #   P_num_kv_replica=4; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_match-b2", 0): [
        (0, [[0, 1, 2, 3]], [[100, 101, 102, 103]], False),
    ],
    ("kv_match-b2", 1): [
        (1, [[0, 1, 2, 3]], [[100, 101, 102, 103]], False),
    ],
    # kv_match-b3: P_TP=64, P_DCP=4, D_TP=16, D_DCP=4, hr=0.5
    #   P_num_kv_replica=2; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_match-b3", 0): [
        (0, [[0, 1, 2, 3]], [[100, 101, 102, 103]], True),
        (8, [[0, 1, 2, 3]], [[100, 101, 102, 103]], True),
    ],
    ("kv_match-b3", 1): [
        (1, [[0, 1, 2, 3]], [[100, 101, 102, 103]], True),
        (9, [[0, 1, 2, 3]], [[100, 101, 102, 103]], True),
    ],
    # kv_match-c1: P_TP=16, P_DCP=4, D_TP=16, D_DCP=4, hr=1.0
    #   P_num_kv_replica=1; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_match-c1", 0): [
        (0, [[0, 1, 2, 3]], [[100, 101, 102, 103]], False),
    ],
    ("kv_match-c1", 1): [
        (1, [[0, 1, 2, 3]], [[100, 101, 102, 103]], False),
    ],
    # kv_match-c2: P_TP=64, P_DCP=4, D_TP=64, D_DCP=4, hr=1.0
    #   P_num_kv_replica=2; rank = kv_head*(P_DCP*P_num_kv_replica) + dcp_rank
    ("kv_match-c2", 0): [
        (0, [[0, 1, 2, 3]], [[100, 101, 102, 103]], False),
    ],
    ("kv_match-c2", 1): [
        (1, [[0, 1, 2, 3]], [[100, 101, 102, 103]], False),
    ],
}
# fmt: on


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════


def _kv_per_rank(tp, dcp, num_kv_heads=NUM_KV_HEADS):
    attn_tp = tp // dcp
    if num_kv_heads >= attn_tp:
        return num_kv_heads // attn_tp
    return 1


def _compute_block_len(tp, dcp, num_kv_heads=NUM_KV_HEADS, block_size=BLOCK_SIZE):
    """Per-slab block_len = block_size * kv_per_rank * head_dim * 2 (bf16).

    K and V are separate NIXL regions, so block_lens entries cover ONE slab.
    ``block_size`` defaults to BLOCK_SIZE; pass a different value per side to
    model het-page topologies (decode_bs = page_R * prefill_bs).
    """
    kv = _kv_per_rank(tp, dcp, num_kv_heads)
    return block_size * kv * HEAD_DIM * 2


@dataclass
class FakeRemoteMeta:
    engine_id: str = "pfx"
    request_id: str = "req-1"
    block_ids: list = field(default_factory=list)
    # Stamped scheduler-side (build_connector_meta); consumed by the het-page
    # fragment read for the prompt-end guard and the APC cached-prefix offset.
    num_tokens: int = 0
    num_computed_tokens: int = 0


@dataclass
class FakeReadMeta:
    remote: FakeRemoteMeta = field(default_factory=FakeRemoteMeta)
    local_physical_block_ids: list = field(default_factory=list)
    awaiting_kvs: bool = True


def _build_prefill_metadata(
    p_tp_rank, P_TP, P_DCP, p_block_len, num_groups=1, prefill_block_size=BLOCK_SIZE
):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlAgentMetadata,
    )

    base_addrs = [
        0x10000000 + p_tp_rank * 0x1000000 + g * 0x100000 for g in range(num_groups)
    ]
    return NixlAgentMetadata(
        engine_id="pfx",
        agent_metadata=b"fake_agent_metadata",
        kv_caches_base_addr=base_addrs,
        device_id=0,
        num_blocks=NUM_BLOCKS,
        block_lens=[p_block_len] * num_groups,
        block_strides=[p_block_len] * num_groups,
        kv_cache_layout="LBNHC",
        block_size=prefill_block_size,
        ssm_sizes=(0, 0),
        attn_backend_name="neuron",
        physical_blocks_per_logical_kv_block=1,
        dcp_size=P_DCP,
    )


def _build_worker(
    d_tp_rank,
    D_TP,
    D_DCP,
    P_TP,
    P_DCP,
    num_groups=1,
    decode_block_size=BLOCK_SIZE,
    num_kv_heads=NUM_KV_HEADS,
):
    """Build a NeuronNixlConnectorWorker with real TransferTopology.

    ``decode_block_size`` defaults to BLOCK_SIZE; pass a larger value (with a
    smaller prefill block via ``_do_handshake(prefill_block_size=...)``) to model
    a het-page topology (decode_bs = page_R * prefill_bs). ``num_kv_heads=1``
    models an MLA model (GLM/DeepSeek), for which head_ratio == 1 at ANY TP;
    pass the same value to ``_do_handshake``.
    """
    from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
        NeuronNixlConnectorWorker,
    )
    from vllm.distributed.kv_transfer.kv_connector.utils import TransferTopology

    worker = object.__new__(NeuronNixlConnectorWorker)

    d_block_len = _compute_block_len(
        D_TP, D_DCP, num_kv_heads=num_kv_heads, block_size=decode_block_size
    )
    p_block_len = _compute_block_len(P_TP, P_DCP, num_kv_heads=num_kv_heads)
    D_DCP_rank = d_tp_rank % D_DCP
    D_effective_tp = D_TP // D_DCP
    D_effective_rank = d_tp_rank // D_DCP

    worker.tp_rank = d_tp_rank
    worker.engine_id = "decode-0"
    worker.device_id = 0
    worker.num_blocks = NUM_BLOCKS
    worker.block_len_per_layer = [d_block_len] * num_groups
    worker.num_regions = num_groups
    # Neuron K/V slabs are dense block-major, so stride == block_len. The base
    # __init__ creates this list; these tests hand-assemble the worker instead.
    worker.block_stride_per_layer = [d_block_len] * num_groups
    worker.block_size = decode_block_size
    worker.nixl_memory_type = "VRAM"
    worker.use_host_buffer = False

    worker._local_dcp_size = D_DCP
    worker._local_dcp_rank = D_DCP_rank
    worker._remote_dcp = {}
    worker._head_ratio = {}
    worker._remote_prefill_bs = {}
    worker._remote_tp_size = {}
    worker._producer_fanin = {}
    worker._inverse_handle_cache = {}

    # Per-engine state (defaultdicts to match real behavior)
    worker.dst_num_blocks = {}
    # vLLM 0.30 base __init__ state (#53780) read by _read_blocks.
    worker.dst_region_num_blocks = {}
    worker.dst_region_group_ids = {}
    worker.dst_uses_region_group_mapping = {}
    worker.dst_region_mem_types = {}
    # Base __init__ state the replaced read path stamps (TTL eviction).
    worker._engine_last_active = {}
    # Base __init__ state the read-path guards and the invalid-peer release read.
    worker._invalid_remote_engines = set()
    worker._failed_remote_engines = set()
    worker._invalid_engine_backoff = {}
    worker._recv_failures = set()
    worker._remote_agents = defaultdict(dict)
    worker.dst_xfer_side_handles = defaultdict(dict)
    worker.src_xfer_handles_by_block_size = {}
    worker.src_xfer_handles_by_tp_ratio = {}
    worker.src_blocks_data = []
    worker._recving_transfers = defaultdict(list)
    worker._recving_metadata = {}
    worker.tp_mappings = {}
    worker._failed_recv_reqs = set()
    worker._invalid_block_ids = set()
    worker.kv_caches_base_addr = defaultdict(dict)
    worker.kv_caches_base_addr["decode-0"][d_tp_rank] = [
        0x2000000 + g * 0x100000 for g in range(num_groups)
    ]
    worker.enforce_compat_hash = False
    worker.compat_hash = "test_hash"
    # Production sets world_size = get_tensor_model_parallel_world_size() = the
    # FULL decode TP (DCP is nested within TP), which is what the routing and
    # _producer_fanin_map enumerate over; matches this file's own derivation
    # comment (D_ranks_per_dcp_group = D_TP // D_DCP = world_size // D_DCP).
    worker.world_size = D_TP
    worker._is_hma_required = num_groups > 1
    worker._is_mamba_group = [False] * num_groups

    worker._has_mamba = False
    worker.use_mla = False
    worker._physical_blocks_per_logical_kv_block = 1
    worker._logical_num_blocks = NUM_BLOCKS
    worker.kv_cache_config = MagicMock()
    worker.kv_cache_config.kv_cache_groups = [MagicMock() for _ in range(num_groups)]
    for g in worker.kv_cache_config.kv_cache_groups:
        g.kv_cache_spec = MagicMock()
        g.kv_cache_spec.__class__ = type("FakeSpec", (), {})
        # Real ints so the het-page fragment reader can do block-size arithmetic
        # (dbs // page_R). Non-SWA so is_swa is False and the sw terms are no-ops.
        g.kv_cache_spec.block_size = decode_block_size
        g.kv_cache_spec.sliding_window = 0

    worker.vllm_config = MagicMock()
    worker.vllm_config.model_config.get_total_num_kv_heads.return_value = num_kv_heads
    worker.kv_transfer_config = MagicMock()
    worker.kv_transfer_config.get_from_extra_config.return_value = True
    worker._physical_tp_size = D_TP
    worker._physical_tp_rank = d_tp_rank

    # Real TransferTopology with a fake attention backend matching the
    # per-slab contract: 4-D blocks-first shape of ONE K (or V) slab.
    class FakeAttnBackend:
        @staticmethod
        def get_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size):
            return (num_blocks, num_kv_heads, block_size, head_size)

        @staticmethod
        def get_name():
            return "FAKE_ATTN"

    worker.transfer_topo = TransferTopology(
        tp_rank=D_effective_rank,
        tp_size=D_effective_tp,
        block_size=decode_block_size,
        engine_id="decode-0",
        is_mla=False,
        is_mamba=False,
        total_num_kv_heads=num_kv_heads,
        attn_backends=[FakeAttnBackend],
        tensor_shape=None,
    )
    # Patch tp_ratio to always return 1, matching what register_kv_caches does.
    worker.transfer_topo.tp_ratio = lambda remote_tp_size: 1

    # nixl_wrapper: only mock at the RDMA level
    nixl_wrapper = MagicMock()
    handle_counter = [0]

    def _make_handle(*args, **kwargs):
        handle_counter[0] += 1
        return handle_counter[0]

    nixl_wrapper.add_remote_agent.return_value = "remote_agent_pfx"
    nixl_wrapper.get_xfer_descs.return_value = "fake_descs"
    nixl_wrapper.prep_xfer_dlist.side_effect = _make_handle
    nixl_wrapper.make_prepped_xfer.side_effect = _make_handle
    nixl_wrapper.transfer = MagicMock()
    nixl_wrapper.send_notif = MagicMock()
    worker.nixl_wrapper = nixl_wrapper

    # Register local xfer handler for both local and remote block sizes
    worker.src_xfer_handles_by_block_size[BLOCK_SIZE] = _make_handle()
    if decode_block_size != BLOCK_SIZE:
        worker.src_xfer_handles_by_block_size[decode_block_size] = _make_handle()

    # For _read_blocks: mock at the level we want to observe
    worker._read_blocks = MagicMock()

    return worker


def _do_handshake(
    worker,
    P_TP,
    P_DCP,
    num_groups=1,
    prefill_block_size=BLOCK_SIZE,
    num_kv_heads=NUM_KV_HEADS,
):
    """Run real add_remote_agent through the full upstream path."""
    from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
        NeuronNixlConnectorWorker,
    )

    p_block_len = _compute_block_len(
        P_TP, P_DCP, num_kv_heads=num_kv_heads, block_size=prefill_block_size
    )

    result = {}
    for rank in range(P_TP):
        meta = _build_prefill_metadata(
            rank, P_TP, P_DCP, p_block_len, num_groups, prefill_block_size
        )
        NeuronNixlConnectorWorker.add_remote_agent(worker, meta, rank, P_TP)
        result[rank] = f"remote_agent_pfx_rank{rank}"

    # The base handshake done-callback publishes every rank at once, and the read
    # path starts a handshake for an engine that is not published yet.
    worker._remote_agents["pfx"] = {(0, rank): name for rank, name in result.items()}
    return result


def _run_read(
    worker,
    num_remote_blks,
    num_local_blks,
    num_groups=1,
    swa_remote_blks=None,
    swa_local_blks=None,
    num_tokens=0,
    num_computed_tokens=0,
):
    """Execute _read_blocks_for_req and return call details.

    Args:
        num_remote_blks: Number of remote blocks for group 0 (global attention).
        num_local_blks: Number of local blocks for group 0.
        num_groups: Number of KV groups. If >1, adds SWA groups with fewer blocks.
        swa_remote_blks: Remote block count for SWA groups (default: num_remote_blks // 2).
        swa_local_blks: Local block count for SWA groups (default: num_local_blks // 2).
    """
    from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
        NeuronNixlConnectorWorker,
    )

    remote_block_ids = [list(range(num_remote_blks))]
    local_block_ids = [list(range(100, 100 + num_local_blks))]

    if num_groups > 1:
        swa_r = swa_remote_blks if swa_remote_blks is not None else num_remote_blks // 2
        swa_l = swa_local_blks if swa_local_blks is not None else num_local_blks // 2
        for _ in range(num_groups - 1):
            remote_block_ids.append(list(range(200, 200 + swa_r)))
            local_block_ids.append(list(range(300, 300 + swa_l)))

    meta = FakeReadMeta(
        remote=FakeRemoteMeta(
            engine_id="pfx",
            block_ids=remote_block_ids,
            num_tokens=num_tokens,
            num_computed_tokens=num_computed_tokens,
        ),
        local_physical_block_ids=local_block_ids,
    )

    worker._read_blocks.reset_mock()
    NeuronNixlConnectorWorker._read_blocks_for_req(worker, "req-1", meta)

    results = []
    for c in worker._read_blocks.call_args_list:
        results.append(
            {
                "remote_rank": c.kwargs["read_spec"].remote_rank,
                "remote_block_ids": c.kwargs["read_spec"].remote_block_ids,
                "local_block_ids": c.kwargs["read_spec"].local_block_ids,
                "local_xfer_side_handle": c.kwargs["local_xfer_side_handle"],
                # The producer-side early-free protocol: the decode-computed fan_in
                # rides on expected_consumers, which the base read appends to the
                # wire notif as f"{remote_request_id}:{expected_consumers}".
                "remote_request_id": c.kwargs.get("remote_request_id"),
                "expected_consumers": c.kwargs.get("expected_consumers"),
            }
        )
    return results


# ═══════════════════════════════════════════════════════════════════════════
# Topology parameters
# ═══════════════════════════════════════════════════════════════════════════

KV_SPLIT_TOPOLOGIES = [
    pytest.param(4, 2, 16, 4, 2.0, id="kv_split-a1"),
    pytest.param(32, 2, 128, 4, 1.0, id="kv_split-a2"),
    pytest.param(8, 2, 64, 4, 2.0, id="kv_split-a3"),
    pytest.param(4, 2, 4, 4, 0.5, id="kv_split-b1"),
    pytest.param(64, 2, 64, 4, 1.0, id="kv_split-b2"),
    pytest.param(32, 2, 16, 4, 0.5, id="kv_split-b3"),
    pytest.param(4, 2, 8, 4, 1.0, id="kv_split-c1"),
    pytest.param(32, 2, 64, 4, 1.0, id="kv_split-c2"),
]

KV_MERGE_TOPOLOGIES = [
    pytest.param(16, 4, 16, 2, 2.0, id="kv_merge-a1"),
    pytest.param(64, 4, 64, 2, 1.0, id="kv_merge-a2"),
    pytest.param(16, 4, 32, 2, 2.0, id="kv_merge-a3"),
    pytest.param(16, 4, 4, 2, 0.5, id="kv_merge-b1"),
    pytest.param(128, 4, 32, 2, 1.0, id="kv_merge-b2"),
    pytest.param(64, 4, 4, 2, 0.25, id="kv_merge-b3"),
    pytest.param(8, 4, 4, 2, 1.0, id="kv_merge-c1"),
    pytest.param(64, 4, 32, 2, 1.0, id="kv_merge-c2"),
]

KV_MATCH_TOPOLOGIES = [
    pytest.param(8, 4, 16, 4, 2.0, id="kv_match-a1"),
    pytest.param(64, 4, 128, 4, 1.0, id="kv_match-a2"),
    pytest.param(16, 4, 64, 4, 2.0, id="kv_match-a3"),
    pytest.param(16, 4, 8, 4, 0.5, id="kv_match-b1"),
    pytest.param(128, 4, 64, 4, 1.0, id="kv_match-b2"),
    pytest.param(64, 4, 16, 4, 0.5, id="kv_match-b3"),
    pytest.param(16, 4, 16, 4, 1.0, id="kv_match-c1"),
    pytest.param(64, 4, 64, 4, 1.0, id="kv_match-c2"),
]

ALL_TOPOLOGIES = KV_SPLIT_TOPOLOGIES + KV_MERGE_TOPOLOGIES + KV_MATCH_TOPOLOGIES


# ═══════════════════════════════════════════════════════════════════════════
# Test class
# ═══════════════════════════════════════════════════════════════════════════


class TestTopologyGrid:
    """End-to-end test for all 24 topology cases against hardcoded ground truth.

    For each case, exercises D rank 0 and D rank 1 through:
      1. _nixl_handshake (verifies add_remote_agent called for all P ranks)
      2. add_remote_agent (the Neuron override fully replaces the base's and
         calls _validate_remote_agent_handshake itself before registering)
      3. _read_blocks_for_req
    Then asserts against the GROUND_TRUTH dictionary:
      a. Correct P ranks are read
      b. Correct remote blocks are read
      c. Correct head handling (split handles for merge, offset for split)
      d. Correct local blocks written (interleaved or compressed)
    """

    @pytest.mark.parametrize("P_TP,P_DCP,D_TP,D_DCP,expected_hr", ALL_TOPOLOGIES)
    def test_d_rank_0(self, P_TP, P_DCP, D_TP, D_DCP, expected_hr, request):
        test_id = request.node.callspec.id
        self._run_case(0, P_TP, P_DCP, D_TP, D_DCP, expected_hr, test_id)

    @pytest.mark.parametrize("P_TP,P_DCP,D_TP,D_DCP,expected_hr", ALL_TOPOLOGIES)
    def test_d_rank_1(self, P_TP, P_DCP, D_TP, D_DCP, expected_hr, request):
        test_id = request.node.callspec.id
        self._run_case(1, P_TP, P_DCP, D_TP, D_DCP, expected_hr, test_id)

    def _run_case(self, d_tp_rank, P_TP, P_DCP, D_TP, D_DCP, expected_hr, test_id):
        worker = _build_worker(d_tp_rank, D_TP, D_DCP, P_TP, P_DCP)

        # Step 1: _nixl_handshake
        handshake_result = _do_handshake(worker, P_TP, P_DCP)

        assert len(handshake_result) == P_TP
        assert set(handshake_result.keys()) == set(range(P_TP))
        assert worker._remote_dcp["pfx"] == P_DCP
        # Each physical P rank gets its own handle (no cross-DCP deduplication)
        assert len(worker.dst_xfer_side_handles["pfx"]) == P_TP, (
            f"Expected {P_TP} handles (one per physical P rank), "
            f"got {len(worker.dst_xfer_side_handles['pfx'])}"
        )

        # Step 2: verify remote descriptors have correct head offset and size
        assert worker.transfer_topo is not None
        self._verify_remote_descriptors(worker, d_tp_rank, P_TP, P_DCP, D_TP, D_DCP)

        # Step 3: _read_blocks_for_req
        seq_ratio = P_DCP / D_DCP
        if seq_ratio > 1:
            num_remote_blks, num_local_blks = 4, int(4 * seq_ratio)
        elif seq_ratio < 1:
            num_remote_blks, num_local_blks = 8, 4
        else:
            num_remote_blks, num_local_blks = 4, 4

        actual = _run_read(worker, num_remote_blks, num_local_blks)

        # Look up hardcoded ground truth
        expected = GROUND_TRUTH[(test_id, d_tp_rank)]

        # Assert (a): correct P ranks
        actual_ranks = [r["remote_rank"] for r in actual]
        expected_ranks = [e[0] for e in expected]
        assert actual_ranks == expected_ranks, (
            f"[{test_id}, D rank {d_tp_rank}] P ranks: "
            f"got {actual_ranks}, expected {expected_ranks}"
        )

        # Assert (b): correct remote blocks
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert a["remote_block_ids"] == e[1], (
                f"[{test_id}, D rank {d_tp_rank}] call {i} (P rank {a['remote_rank']}): "
                f"remote_block_ids {a['remote_block_ids']} != {e[1]}"
            )

        # Assert (c): split handles used correctly for inverse head ratio
        # When inverse_hr > 1 (uses_split=True in ground truth), reads to
        # different P head ranks must use DISTINCT local handles (from
        # src_xfer_handles_by_tp_ratio). When inverse_hr == 1, all reads
        # sharing the same DCP rank use the SAME handle.
        expects_split = any(e[3] for e in expected)
        handles_seen = [a["local_xfer_side_handle"] for a in actual]
        if expects_split:
            assert len(set(handles_seen)) > 1, (
                f"[{test_id}, D rank {d_tp_rank}] split handles expected "
                f"distinct values per head rank, got {handles_seen}"
            )
        else:
            assert len(set(handles_seen)) == 1, (
                f"[{test_id}, D rank {d_tp_rank}] non-split case should use "
                f"same handle for all reads, got {handles_seen}"
            )

        # Assert (d): correct local blocks to write
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert a["local_block_ids"] == e[2], (
                f"[{test_id}, D rank {d_tp_rank}] call {i} (P rank {a['remote_rank']}): "
                f"local_block_ids {a['local_block_ids']} != {e[2]}"
            )

    def _verify_remote_descriptors(self, worker, d_tp_rank, P_TP, P_DCP, D_TP, D_DCP):
        """Verify remote descriptors use the right head offset and size. Our
        head_ratio logic: ==1 delegates upstream at local_block_len; >1 (split)
        registers at D's block_len; <1 (merge) registers at P's block_len.
        """
        d_block_len = _compute_block_len(D_TP, D_DCP)
        p_block_len = _compute_block_len(P_TP, P_DCP)
        head_ratio = p_block_len / d_block_len

        # Identify remote descriptor calls by address range: prefill addresses
        # start at 0x10000000, local decode addresses at 0x2000000.
        xfer_calls = worker.nixl_wrapper.get_xfer_descs.call_args_list
        remote_desc_calls = []
        for call in xfer_calls:
            blocks_data = call[0][0]
            if blocks_data and blocks_data[0][0] >= 0x10000000:
                remote_desc_calls.append(blocks_data)

        # Each physical P rank gets its own descriptor set
        assert len(remote_desc_calls) == P_TP, (
            f"Expected {P_TP} remote descriptor registrations (one per P rank), "
            f"got {len(remote_desc_calls)}"
        )

        for blocks_data in remote_desc_calls:
            assert len(blocks_data) > 0, "No descriptors registered"

            # Each descriptor: (addr, length, device_id)
            desc_lens = set(d[1] for d in blocks_data)

            if head_ratio >= 1:
                # Split or match: descriptor length = D's block_len.
                for desc_len in desc_lens:
                    assert desc_len == d_block_len, (
                        f"head_ratio={head_ratio:.1f}: descriptor "
                        f"length {desc_len} should equal D's block_len "
                        f"{d_block_len}"
                    )
            else:
                # Merge: D reads full remote block (P's smaller block).
                # Descriptor length = P's block_len.
                for desc_len in desc_lens:
                    assert desc_len == p_block_len, (
                        f"head_ratio={head_ratio:.2f} (merge): descriptor "
                        f"length {desc_len} should equal P's block_len "
                        f"{p_block_len}"
                    )


# ═══════════════════════════════════════════════════════════════════════════
# Handshake validation: the Neuron add_remote_agent override replaces the
# base's add_remote_agent, which upstream is the only caller of
# _validate_remote_agent_handshake. The override must invoke the hook itself,
# before writing any per-engine state, so an unsupported topology fails fast
# at handshake instead of half-working and dying mid-serve.
# ═══════════════════════════════════════════════════════════════════════════


class TestHandshakeValidation:
    def _prefill_meta(self, P_TP, P_DCP):
        p_block_len = _compute_block_len(P_TP, P_DCP)
        return _build_prefill_metadata(0, P_TP, P_DCP, p_block_len)

    def test_plain_tp_downshift_rejected(self):
        # P_TP=16 -> D_TP=8 with dcp=1 on both sides: the extra prefill
        # ranks have no reader, so add_remote_agent must raise at handshake.
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            NeuronNixlConnectorWorker,
        )

        worker = _build_worker(0, 8, 1, 16, 1)
        meta = self._prefill_meta(16, 1)
        with pytest.raises(RuntimeError, match="Unsupported DI topology"):
            NeuronNixlConnectorWorker.add_remote_agent(worker, meta, 0, 16)

    def test_rejected_handshake_leaves_no_partial_state(self):
        # The hook runs before any per-engine state is written, so a
        # rejected handshake must not leave a half-registered engine behind.
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            NeuronNixlConnectorWorker,
        )

        worker = _build_worker(0, 8, 1, 16, 1)
        meta = self._prefill_meta(16, 1)
        with pytest.raises(RuntimeError):
            NeuronNixlConnectorWorker.add_remote_agent(worker, meta, 0, 16)
        assert worker._remote_dcp == {}
        assert worker._head_ratio == {}
        assert worker._remote_tp_size == {}
        assert worker.tp_mappings == {}
        worker.nixl_wrapper.add_remote_agent.assert_not_called()

    def test_dcp_downshift_admitted(self):
        # tp16/dcp2 -> tp8: prefill TP exceeds decode TP but DCP shards the
        # KV, so every prefill rank has a reader and the hook must admit it.
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            NeuronNixlConnectorWorker,
        )

        worker = _build_worker(0, 8, 1, 16, 2)
        meta = self._prefill_meta(16, 2)
        NeuronNixlConnectorWorker._validate_remote_agent_handshake(worker, meta, 16)

    def test_equal_tp_admitted(self):
        # Boundary: P_TP == D_TP at dcp=1 is a plain supported topology.
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            NeuronNixlConnectorWorker,
        )

        worker = _build_worker(0, 8, 1, 8, 1)
        meta = self._prefill_meta(8, 1)
        NeuronNixlConnectorWorker._validate_remote_agent_handshake(worker, meta, 8)


# ═══════════════════════════════════════════════════════════════════════════
# Empty-local-blocks read: a DI pull with nothing to write locally (e.g. a
# prefix-cache hit already filled the prompt) must be a clean no-op. num_groups
# has to be anchored on the local side; anchoring on the remote count and
# indexing the empty local side raises IndexError and kills the EngineCore.
# ═══════════════════════════════════════════════════════════════════════════


class TestEmptyLocalRead:
    def _worker_for_empty_local(self):
        # A typical DI topology: P_TP4 -> D_TP8, head_ratio=2, DCP=1.
        worker = _build_worker(0, D_TP=8, D_DCP=1, P_TP=4, P_DCP=1)
        _do_handshake(worker, P_TP=4, P_DCP=1)
        return worker

    def test_empty_local_notifies_producer_and_records_no_transfer(self):
        """Empty local blocks + a populated remote must delegate to _read_blocks
        with empty block lists (so the base still sends the producer notif) and
        record no _recving_transfers entry. A spurious entry would be reported
        "done recving" and trip the scheduler's req-ownership assert (DP>1 crash).
        """
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            NeuronNixlConnectorWorker,
        )

        worker = self._worker_for_empty_local()
        meta = FakeReadMeta(
            remote=FakeRemoteMeta(
                engine_id="pfx",
                block_ids=[[0, 23, 24, 383, 384], list(range(27, 53))],
            ),
            local_physical_block_ids=[],
        )

        worker._read_blocks.reset_mock()
        # Must not raise IndexError.
        NeuronNixlConnectorWorker._read_blocks_for_req(worker, "req-empty", meta)

        # Must still delegate to _read_blocks to trigger the producer notif.
        assert worker._read_blocks.call_count >= 1, (
            "empty-local must call _read_blocks to trigger the producer send_notif"
        )
        # Every call carries empty block lists (the notif-only path).
        for c in worker._read_blocks.call_args_list:
            spec = c.kwargs["read_spec"]
            assert spec.local_block_ids == [], (
                f"empty-local read must pass empty local_block_ids, got {spec.local_block_ids}"
            )
            assert spec.remote_block_ids == []
        # Load-bearing invariant: no _recving_transfers entry, so nothing is
        # later reported "done recving".
        assert "req-empty" not in worker._recving_transfers, (
            "empty-local must NOT create a _recving_transfers entry (would be "
            "reported done_recving and crash the scheduler's req-ownership assert)"
        )

    def test_empty_local_notifies_the_correct_producer_rank(self):
        """The notified rank must match what the real-read path targets. For
        decode rank 0 with P_TP4->D_TP8 (head_ratio=2, DCP=1), that's prefill
        rank 0."""
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            NeuronNixlConnectorWorker,
        )

        worker = self._worker_for_empty_local()  # d_tp_rank 0
        meta = FakeReadMeta(
            remote=FakeRemoteMeta(engine_id="pfx", block_ids=[[1, 2], [3, 4]]),
            local_physical_block_ids=[],
        )
        worker._read_blocks.reset_mock()
        NeuronNixlConnectorWorker._read_blocks_for_req(worker, "req-empty", meta)

        ranks = sorted(
            c.kwargs["read_spec"].remote_rank
            for c in worker._read_blocks.call_args_list
        )
        assert ranks == [0], f"decode rank 0 must notify prefill rank 0, got {ranks}"

        # The empty-local notif-only path must ALSO carry the fan-in --
        # TestFanInStampedIntoRead only exercises the real-read site. A prefix-cache
        # hit reads zero local blocks and takes this path; dropping the fan-in here
        # (while keeping it on the real read) reverts the producer to the 30s lease
        # -> the lane-cap stall. fan_in=2 (P_TP4->D_TP8).
        for c in worker._read_blocks.call_args_list:
            assert c.kwargs["expected_consumers"] == 2, (
                "empty-local read must pass the fan-in as expected_consumers, got "
                f"{c.kwargs.get('expected_consumers')!r}"
            )
            assert c.kwargs["remote_request_id"] == meta.remote.request_id, (
                "the request id must reach the base unstamped, got "
                f"{c.kwargs['remote_request_id']!r}"
            )

    def test_nonempty_local_still_reads(self):
        """Guard against over-correction: a normal (2,2) pull must still issue reads."""
        worker = self._worker_for_empty_local()
        results = _run_read(worker, num_remote_blks=4, num_local_blks=4)
        assert len(results) > 0  # the fix must not suppress real reads


# ═══════════════════════════════════════════════════════════════════════════
# Zero-read DCP rank completion: when D_DCP > P_DCP (seq_ratio < 1) and the
# prompt is shorter than D_DCP blocks, the interleave leaves high-position DCP
# ranks with no blocks to read. Those ranks post no transfer, so without a
# _recving_transfers entry get_finished never reports the request from them and
# the all-ranks completion barrier hangs forever (-> TTL eviction). The worker
# must register an empty entry for such an owned request. Regression guard for
# the Ptp8dcp1_Dtp32dcp4 DCP DI hang.
# ═══════════════════════════════════════════════════════════════════════════


class TestZeroReadDcpRankCompletion:
    def _worker_dcp_pos(self, d_dcp_rank):
        # P_TP4/P_DCP1 -> D_TP32/D_DCP4 (seq_ratio 0.25). d_tp_rank picks the
        # DCP position: rank 2 and 3 are the high positions that go empty on a
        # short prompt.
        worker = _build_worker(d_dcp_rank, D_TP=32, D_DCP=4, P_TP=4, P_DCP=1)
        _do_handshake(worker, P_TP=4, P_DCP=1)
        return worker

    def _run(self, worker, num_remote_blks, num_local_blks, req_id, owned):
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            NeuronNixlConnectorWorker,
        )

        if owned:
            worker._recving_metadata[req_id] = object()
        meta = FakeReadMeta(
            remote=FakeRemoteMeta(
                engine_id="pfx", block_ids=[list(range(num_remote_blks))]
            ),
            local_physical_block_ids=[list(range(100, 100 + num_local_blks))],
        )
        worker._read_blocks.reset_mock()
        NeuronNixlConnectorWorker._read_blocks_for_req(worker, req_id, meta)
        return meta

    def test_empty_stride_rank_records_completion_when_owned(self):
        """A DCP position with an empty stride (2-block prompt, DCP pos 2) posts
        no read but must still register an empty _recving_transfers entry so the
        completion barrier can finish."""
        worker = self._worker_dcp_pos(2)  # DCP position 2
        self._run(
            worker, num_remote_blks=2, num_local_blks=2, req_id="req-owned", owned=True
        )
        assert worker._read_blocks.call_count == 0, "this rank has no blocks to read"
        assert "req-owned" in worker._recving_transfers, (
            "an owned zero-read rank must register an empty completion entry, "
            "else get_finished never reports it and the request hangs"
        )
        assert worker._recving_transfers["req-owned"] == []

    def test_reading_rank_unaffected(self):
        """A DCP position that does have blocks (pos 0) reads normally; the fix
        is a no-op there (real handles create the key)."""
        worker = self._worker_dcp_pos(0)  # DCP position 0 owns block 0
        self._run(
            worker, num_remote_blks=2, num_local_blks=2, req_id="req-read", owned=True
        )
        assert worker._read_blocks.call_count > 0

    def test_unowned_req_not_fabricated(self):
        """Ownership gate: a req this engine never scheduled (absent from
        _recving_metadata) must NOT get a fabricated entry — that is the DP>1
        disowned-abort case the guard protects."""
        worker = self._worker_dcp_pos(2)
        self._run(
            worker,
            num_remote_blks=2,
            num_local_blks=2,
            req_id="req-foreign",
            owned=False,
        )
        assert "req-foreign" not in worker._recving_transfers


# ═══════════════════════════════════════════════════════════════════════════
# Partial prefix-cache hit: read the SUFFIX (newest) remote blocks, not the
# front. On a partial hit the decode side already has the shared prompt prefix
# cached locally and only allocated the uncached tail (num_local < num_remote).
# Front-aligning would load the cached prefix's KV into the tail slots so decode
# attends the wrong tokens (regurgitates a shared few-shot exemplar instead of
# answering the real question). Must match upstream _apply_prefix_caching's
# ``remote[-num_local:]`` end-trim. Regression guard for that front-alignment issue.
# ═══════════════════════════════════════════════════════════════════════════


class TestPartialPrefixCacheSuffix:
    def _worker(self):
        # Production DI topology: P_TP4 -> D_TP8, head_ratio=2, DCP=1.
        worker = _build_worker(0, D_TP=8, D_DCP=1, P_TP=4, P_DCP=1)
        _do_handshake(worker, P_TP=4, P_DCP=1)
        return worker

    def test_partial_hit_reads_suffix_not_front(self):
        """local=2, remote=7: must read the LAST 2 remote blocks (the uncached
        tail), never the first 2 (the cached prefix)."""
        worker = self._worker()
        results = _run_read(worker, num_remote_blks=7, num_local_blks=2)
        assert len(results) > 0
        for c in results:
            for remote_group in c["remote_block_ids"]:
                if not remote_group:
                    continue
                # remote block IDs are range(7) => [0..6]; suffix of len 2 == [5, 6].
                assert remote_group == [5, 6], (
                    "partial prefix-cache hit must read the SUFFIX remote blocks "
                    f"(expected [5, 6], the newest), got {remote_group}. Front-"
                    "aligning ([0, 1]) loads cached-prefix KV into the tail slots."
                )

    def test_full_pull_is_unchanged(self):
        """local==remote: full pull must read every remote block in order (the
        suffix fix is a strict no-op here, protecting bs=32 / production)."""
        worker = self._worker()
        results = _run_read(worker, num_remote_blks=5, num_local_blks=5)
        assert len(results) > 0
        for c in results:
            for remote_group in c["remote_block_ids"]:
                if not remote_group:
                    continue
                assert remote_group == [0, 1, 2, 3, 4], (
                    f"full pull must be unchanged, got {remote_group}"
                )

    def test_partial_hit_local_slot_count_matches(self):
        """The read must fill exactly num_local local slots (no over/under-read)."""
        worker = self._worker()
        results = _run_read(worker, num_remote_blks=8, num_local_blks=3)
        for c in results:
            for local_group, remote_group in zip(
                c["local_block_ids"], c["remote_block_ids"]
            ):
                assert len(local_group) == len(remote_group), (
                    "local/remote read lists must be equal length; "
                    f"got local={local_group} remote={remote_group}"
                )

    def test_swa_group_partial_hit_reads_suffix(self):
        """The SWA (2nd) group must also suffix-align on a partial hit."""
        worker = self._worker()
        # group0 (full attn): remote 7, local 2; group1 (SWA): remote 4, local 1.
        results = _run_read(
            worker,
            num_remote_blks=7,
            num_local_blks=2,
            num_groups=2,
            swa_remote_blks=4,
            swa_local_blks=1,
        )
        assert len(results) > 0
        for c in results:
            groups = c["remote_block_ids"]
            # group1 remote ids are range(200, 204) => [200,201,202,203]; suffix
            # of len 1 == [203] (the newest SWA block).
            if len(groups) > 1 and groups[1]:
                assert groups[1] == [203], (
                    f"SWA group partial hit must read the newest block [203], got {groups[1]}"
                )


# ═══════════════════════════════════════════════════════════════════════════
# SWA (Sliding Window Attention) heterogeneous KV group tests
# ═══════════════════════════════════════════════════════════════════════════

# Pick a representative subset of topologies for SWA testing.
SWA_TOPOLOGIES = [
    pytest.param(4, 2, 16, 4, 2.0, id="swa_split-a1"),
    pytest.param(16, 4, 16, 2, 2.0, id="swa_merge-a1"),
    pytest.param(16, 4, 16, 4, 1.0, id="swa_match-c1"),
]


class TestHetbsFragmentApcOffset:
    """dcp_seq_ratio_fragments must offset the local block list by the cached
    prefix on a decode-side APC hit (prefill DCP > decode DCP, het page size).

    Pure test of the fragment read map -- no worker/handshake. Regression for the
    het-page warm/APC corruption: base update_state_after_alloc trims
    meta.local_physical_block_ids to the uncached TAIL on a prefix-cache hit, while
    meta.remote.block_ids stays the full logical table. Without the cached-prefix
    offset (dec_skip_vb) the reader maps the tail blocks onto PREFIX logical blocks
    (token 0..), corrupting the leading decode tokens. Numbers are the device-
    captured failing config dcp8_to_dcp4kvdp2: dbs=8, pbs=2, R=4, P_DCP=8,
    local_dcp=4, 152-token prompt, 128-token decode-side APC hit.

    Fragment tuple: (gi, local_block_id, local_tok_off, remote_block_id,
    remote_tok_off, n_tok).
    """

    DBS, PBS, P, D = 8, 2, 8, 4

    def _frags(self, local, remote, dr, num_tokens, num_computed):
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            dcp_seq_ratio_fragments,
        )

        return dcp_seq_ratio_fragments(
            local_groups=local,
            remote_groups=remote,
            group_decode_block_sizes=[self.DBS] * len(local),
            group_prefill_block_sizes=[self.PBS] * len(local),
            prefill_dcp=self.P,
            local_dcp=self.D,
            local_dcp_rank=dr,
            num_tokens=num_tokens,
            num_computed_tokens=num_computed,
        )

    def test_full_list_no_offset_is_unchanged(self):
        # Cold / full-miss warm: num_computed=0 => dec_skip_vb=0. dr=0 owns global
        # decode-vblocks 0,4,8,...; local block L=0 is vblock 0, so its first
        # fragment (r=0, gtok=0) reads remote logical block 0.
        remote = [[0, 2, 3, 4, 5, 6, 7, 8, 9, 10]]
        frags = self._frags(
            local=[[1, 2, 3, 4, 5]], remote=remote, dr=0, num_tokens=152, num_computed=0
        )
        first = frags[0][0]  # (gi, lblk, loff, rblk, roff, ntok)
        assert first[1] == 1 and first[2] == 0 and first[3] == remote[0][0]

    def test_trimmed_tail_offsets_onto_true_positions(self):
        # Warm partial APC hit: 128 cached tokens => dec_skip_vb = (128//8)//4 = 4.
        # The trimmed list holds only the rank's uncached tail block (global
        # decode-vblock 16 for dr=0). Its fragments (gtok = 16*8 = 128..) must read
        # remote logical block 128//(2*8) = 8 -- NOT prefix block 0.
        remote = [[0, 2, 3, 4, 5, 6, 7, 8, 9, 10]]
        frags = self._frags(
            local=[[38]], remote=remote, dr=0, num_tokens=152, num_computed=128
        )
        for _pr, flist in frags.items():
            for _gi, lblk, _loff, rblk, _roff, _ntok in flist:
                assert lblk == 38
                assert rblk == remote[0][8], (
                    f"tail block 38 wrongly mapped to remote logical "
                    f"{remote[0].index(rblk)} (expected logical 8); "
                    f"dec_skip_vb offset not applied"
                )

    def test_offset_matches_full_read_for_same_global_block(self):
        # The fragments a rank produces for global decode-vblock 16 must be
        # IDENTICAL whether reached via the full list (L=4) or the trimmed tail
        # list (L=0 with num_computed=128) -- same physical local block id 38.
        remote = [[0, 2, 3, 4, 5, 6, 7, 8, 9, 10]]
        full = self._frags(
            local=[[1, 2, 3, 4, 38]],
            remote=remote,
            dr=0,
            num_tokens=152,
            num_computed=0,
        )
        trimmed = self._frags(
            local=[[38]], remote=remote, dr=0, num_tokens=152, num_computed=128
        )

        def by_block(frags, blk):
            out = []
            for flist in frags.values():
                for f in flist:
                    if f[1] == blk:
                        out.append(f)
            return sorted(out)

        assert by_block(full, 38) == by_block(trimmed, 38)
        assert by_block(trimmed, 38), "expected fragments for the tail block"


# (P_TP, P_DCP, D_TP, D_DCP, prefill_bs): prefill DCP > decode DCP, matched
# effective blocks (decode_bs = seq_ratio * prefill_bs). head_ratio == 1 here via
# equal attn_tp on both sides (NUM_KV_HEADS=8); the num_kv_heads=1 MLA variant is
# TestDcpHetPageFragmentReadMLA below.
_HET_PAGE_CONFIGS = [
    pytest.param(16, 8, 8, 4, 32, id="dcp8_to_dcp4_seqratio2"),
    pytest.param(64, 64, 8, 8, 32, id="dcp64_to_dcp8_seqratio8"),
    pytest.param(64, 64, 4, 4, 16, id="dcp64_to_dcp4_seqratio16"),
]


class TestDcpHetPageFragmentRead:
    """Connector-level read for prefill DCP > decode DCP with het page size
    (decode_bs = page_R * prefill_bs). Drives _read_blocks_for_req end to end
    (RDMA mocked): fragment routing, _get_or_create_inverse_handles split, and
    fan-in stamping. Matched effective blocks => page_R == seq_ratio ==
    P_DCP // D_DCP; head_ratio == 1 (equal attn_tp both sides). Decode rank 0.
    """

    @pytest.mark.parametrize("P_TP,P_DCP,D_TP,D_DCP,p_bs", _HET_PAGE_CONFIGS)
    def test_full_read_fragments_across_ranks(self, P_TP, P_DCP, D_TP, D_DCP, p_bs):
        G = P_DCP // D_DCP  # seq_ratio == page_R
        d_bs = G * p_bs
        w = _build_worker(0, D_TP, D_DCP, P_TP, P_DCP, decode_block_size=d_bs)
        _do_handshake(w, P_TP, P_DCP, prefill_block_size=p_bs)
        # 1 decode block (global decode-vblock 0), 1 prefill logical block, prompt
        # = one decode block: all G fragments land in logical block 0 on ranks 0..G-1.
        reads = _run_read(w, num_remote_blks=1, num_local_blks=1, num_tokens=d_bs)

        # dr=0 reads the contiguous prefill-DCP-rank block {0 .. G-1}, one read each.
        assert sorted(c["remote_rank"] for c in reads) == list(range(G))
        for c in reads:
            assert c["remote_block_ids"] == [[0]]
            assert c["local_block_ids"] == [[100]]
            # Matched effective blocks => fan-in 1 per prefill rank (passed as
            # expected_consumers; the base appends it to the wire notif).
            assert c["expected_consumers"] == 1, c["expected_consumers"]
        # Each fragment slot uses a DISTINCT local split handle (byte offset r*p_bs).
        handles = [c["local_xfer_side_handle"] for c in reads]
        assert len(set(handles)) == G

    @pytest.mark.parametrize("P_TP,P_DCP,D_TP,D_DCP,p_bs", _HET_PAGE_CONFIGS)
    def test_partial_apc_hit_reads_tail_logical_block(
        self, P_TP, P_DCP, D_TP, D_DCP, p_bs
    ):
        G = P_DCP // D_DCP
        d_bs = G * p_bs
        # APC hashes on the effective (coordinator) block = p_bs*P_DCP == d_bs*D_DCP.
        # One cached effective block => dec_skip_vb=1; the trimmed tail decode block
        # lives in prefill LOGICAL block 1 -- must NOT front-align to logical 0.
        effective = p_bs * P_DCP
        w = _build_worker(0, D_TP, D_DCP, P_TP, P_DCP, decode_block_size=d_bs)
        _do_handshake(w, P_TP, P_DCP, prefill_block_size=p_bs)
        reads = _run_read(
            w,
            num_remote_blks=2,
            num_local_blks=1,
            num_tokens=effective + d_bs,
            num_computed_tokens=effective,
        )
        assert reads, "expected fragment reads for the tail block"
        assert sorted(c["remote_rank"] for c in reads) == list(range(G))
        for c in reads:
            assert c["remote_block_ids"] == [[1]], (
                f"APC tail must read prefill logical block 1, not front-align to 0; "
                f"got {c['remote_block_ids']}"
            )
            assert c["local_block_ids"] == [[100]]


class TestDcpHetPageFragmentReadMLA:
    """MLA (num_kv_heads=1, GLM/DeepSeek) het-page read. With a single KV head
    head_ratio == 1 at ANY decode TP, so decode may run attn_tp > 1. Here
    D_TP=16 / D_DCP=8 gives 2 KV-replicas per DCP group => every prefill rank has
    fan-in 2. P_DCP=64 -> D_DCP=8, seq_ratio == page_R == 8. Decode rank 0.

    This is the config the NUM_KV_HEADS=8 harness can't represent (it would give
    head_ratio=2); num_kv_heads=1 is plumbed through _build_worker/_do_handshake.
    """

    def test_full_read_mla_with_decode_replicas(self):
        P_TP, P_DCP, D_TP, D_DCP, p_bs = 64, 64, 16, 8, 32
        G = P_DCP // D_DCP  # seq_ratio == page_R == 8
        d_bs = G * p_bs
        replica = D_TP // D_DCP  # 2 KV replicas => fan-in 2 per prefill rank
        w = _build_worker(
            0, D_TP, D_DCP, P_TP, P_DCP, decode_block_size=d_bs, num_kv_heads=1
        )
        _do_handshake(w, P_TP, P_DCP, prefill_block_size=p_bs, num_kv_heads=1)
        reads = _run_read(w, num_remote_blks=1, num_local_blks=1, num_tokens=d_bs)

        assert sorted(c["remote_rank"] for c in reads) == list(range(G))
        for c in reads:
            assert c["remote_block_ids"] == [[0]]
            assert c["local_block_ids"] == [[100]]
            # 2 KV replicas both read each prefill rank => fan-in 2 (as
            # expected_consumers).
            assert c["expected_consumers"] == replica, c["expected_consumers"]
        assert len({c["local_xfer_side_handle"] for c in reads}) == G


# (P_TP, P_DCP, D_TP, D_DCP): prefill DCP > decode DCP with EQUAL block sizes,
# so page_R == 1 and the read takes the whole-block map, not the fragment map.
# tp // dcp == NUM_KV_HEADS on both sides keeps head_ratio == 1.
_WHOLE_BLOCK_DCP_CONFIGS = [
    pytest.param(16, 2, 8, 1, id="dcp2_to_dcp1_seqratio2"),
    pytest.param(32, 4, 8, 1, id="dcp4_to_dcp1_seqratio4"),
    pytest.param(32, 4, 16, 2, id="dcp4_to_dcp2_seqratio2"),
    pytest.param(64, 8, 8, 1, id="dcp8_to_dcp1_seqratio8"),
]


def _p_dcp_rank_of(p_rank_id, P_TP, P_DCP, num_kv_heads=NUM_KV_HEADS):
    """Recover the prefill DCP rank from a global prefill TP rank id.

    Mirrors ``get_p_rank_id`` in ``_read_blocks_for_req``:
    ``p_rank_id = p_kv_head_rank * (P_DCP * P_num_kv_replica) + p_dcp_rank``.
    """
    p_num_kv_replica = max(1, (P_TP // P_DCP) // num_kv_heads)
    return p_rank_id % (P_DCP * p_num_kv_replica)


def _invariant_pairs(P_DCP, D_DCP, dr, n_cached, remote_ids, local_ids):
    """The (prefill DCP rank, remote block id, local block id) set the layout needs.

    Independent oracle, written from the layout rule and NOT from the code under
    test: with cp_kv_cache_interleave_size == block_size, global block j sits on
    DCP rank ``j % D`` at entry ``j // D``. Decode rank ``dr`` owns the global
    blocks ``{j : j % D_DCP == dr}``; after an APC hit of ``n_cached`` blocks its
    local list index L is global block ``(n_cached + L) * D_DCP + dr``.
    """
    pairs = []
    for L, lid in enumerate(local_ids):
        j = (n_cached + L) * D_DCP + dr
        entry = j // P_DCP
        if entry >= len(remote_ids):
            continue  # past the range that the prefill advertised
        pairs.append((j % P_DCP, remote_ids[entry], lid))
    return sorted(pairs)


def _measured_pairs(reads, P_TP, P_DCP, group=0):
    """Flatten _run_read output into the same comparable tuple set."""
    pairs = []
    for c in reads:
        dcp_rank = _p_dcp_rank_of(c["remote_rank"], P_TP, P_DCP)
        rg = c["remote_block_ids"][group] if c["remote_block_ids"] else []
        lg = c["local_block_ids"][group] if c["local_block_ids"] else []
        assert len(rg) == len(lg), f"unpaired read: remote={rg} local={lg}"
        pairs += [(dcp_rank, r, l) for r, l in zip(rg, lg)]
    return sorted(pairs)


class TestDcpWholeBlockApcOffset:
    """The whole-block DCP read (prefill DCP > decode DCP, page_R == 1) must
    offset the trimmed local list by the decode-side APC hit.

    Regression for the silent wrong-token defect: on a partial prefix-cache hit
    the old map front-aligned the remote index at 0, so it read PREFIX blocks
    into the uncached tail slots. Two separate errors came from this. The remote
    entry missed the ``n_cached // P_DCP`` offset, and the owner rank missed the
    ``n_cached % P_DCP`` rotation. Only an ODD cached-block count shows the
    second error at P_DCP == 2, so both parities are tested here.

    Measured on hardware (TinyLlama TP8, P_DCP=2 -> D_DCP=1, block_size 32):
    with 20 cached blocks the read copied prefill block id 1 (global block 0,
    the prefix opening) into the slot for global block 20 (the question).
    """

    def _worker(self, P_TP, P_DCP, D_TP, D_DCP, dr=0):
        w = _build_worker(dr, D_TP=D_TP, D_DCP=D_DCP, P_TP=P_TP, P_DCP=P_DCP)
        _do_handshake(w, P_TP=P_TP, P_DCP=P_DCP)
        # Equal block sizes => page_R == 1 => the whole-block map under test.
        assert w.block_size == BLOCK_SIZE
        return w

    def test_partial_hit_even_cached_count_offsets_entry(self):
        """P_DCP=2 -> D_DCP=1, 20 cached blocks, 1 tail block: the read must take
        remote entry 10, not entry 0. This is the hardware case."""
        w = self._worker(16, 2, 8, 1)
        # G = 21 global blocks; prefill table = ceil(21/2) = 11; tail = 1.
        reads = _run_read(
            w,
            num_remote_blks=11,
            num_local_blks=1,
            num_computed_tokens=20 * BLOCK_SIZE,
        )
        assert reads, "expected a read for the tail block"
        # Global block 20 is even, so prefill DCP rank 0 owns it, at entry 10.
        assert _measured_pairs(reads, 16, 2) == [(0, 10, 100)], (
            "a partial hit must read the offset remote entry (10), not "
            f"front-align to 0; got {_measured_pairs(reads, 16, 2)}"
        )

    def test_partial_hit_odd_cached_count_rotates_owner_rank(self):
        """P_DCP=2 -> D_DCP=1, 21 cached blocks, 2 tail blocks: the owner ranks
        are CROSSED relative to the front-aligned assignment.

        Global block 21 is odd, so prefill DCP rank 1 owns it, and it must land
        in the FIRST local slot. The old map gave slot 0 to rank 0.
        """
        w = self._worker(16, 2, 8, 1)
        # G = 23 global blocks; prefill table = ceil(23/2) = 12; tail = 2.
        reads = _run_read(
            w,
            num_remote_blks=12,
            num_local_blks=2,
            num_computed_tokens=21 * BLOCK_SIZE,
        )
        assert reads, "expected reads for the two tail blocks"
        expected = [
            (0, 11, 101),  # global block 22 -> rank 0 entry 11 -> 2nd local slot
            (1, 10, 100),  # global block 21 -> rank 1 entry 10 -> 1st local slot
        ]
        assert _measured_pairs(reads, 16, 2) == expected, (
            "an odd cached-block count must rotate the owner rank: global block "
            "21 belongs to prefill DCP rank 1 and must fill local slot 0; got "
            f"{_measured_pairs(reads, 16, 2)}"
        )

    @pytest.mark.parametrize("P_TP,P_DCP,D_TP,D_DCP", _WHOLE_BLOCK_DCP_CONFIGS)
    def test_full_pull_is_unchanged(self, P_TP, P_DCP, D_TP, D_DCP):
        """A cold read (no APC hit) must keep the previous de-interleaved map.

        The offset is 0 here, so the new expression reduces to the old one. This
        protects every topology that works today.
        """
        w = self._worker(P_TP, P_DCP, D_TP, D_DCP)
        seq_ratio = P_DCP // D_DCP
        n_remote = 6
        n_local = n_remote * seq_ratio
        reads = _run_read(w, num_remote_blks=n_remote, num_local_blks=n_local)
        measured = _measured_pairs(reads, P_TP, P_DCP)
        expected = _invariant_pairs(
            P_DCP,
            D_DCP,
            w._local_dcp_rank,
            0,
            list(range(n_remote)),
            list(range(100, 100 + n_local)),
        )
        assert measured == expected, (
            f"cold read must match the layout: expected {expected}, got {measured}"
        )

    @pytest.mark.parametrize("P_TP,P_DCP,D_TP,D_DCP", _WHOLE_BLOCK_DCP_CONFIGS)
    def test_matches_layout_over_cached_counts(self, P_TP, P_DCP, D_TP, D_DCP):
        """Sweep the cached-block count and the tail length against the oracle.

        Covers both parities of ``n_cached % P_DCP``, every decode DCP rank, and
        a tail that runs past the advertised prefill range.
        """
        seq_ratio = P_DCP // D_DCP
        for dr in range(D_DCP):
            w = self._worker(P_TP, P_DCP, D_TP, D_DCP, dr=dr)
            for n_cached in range(0, 2 * P_DCP + 3):
                for tail in range(1, 2 * seq_ratio + 2):
                    # Global blocks this rank still needs: n_cached + tail*D_DCP
                    # at most, so size the prefill table from the global count.
                    G = (n_cached + tail) * D_DCP + dr + 1
                    n_remote = -(-G // P_DCP)
                    remote_ids = list(range(n_remote))
                    local_ids = list(range(100, 100 + tail))
                    reads = _run_read(
                        w,
                        num_remote_blks=n_remote,
                        num_local_blks=tail,
                        num_computed_tokens=n_cached * BLOCK_SIZE * D_DCP,
                    )
                    measured = _measured_pairs(reads, P_TP, P_DCP)
                    expected = _invariant_pairs(
                        P_DCP, D_DCP, dr, n_cached, remote_ids, local_ids
                    )
                    assert measured == expected, (
                        f"P_DCP={P_DCP} D_DCP={D_DCP} dr={dr} "
                        f"n_cached={n_cached} tail={tail}: expected {expected}, "
                        f"got {measured}"
                    )


class TestDcpTopologyGates:
    """The handshake refuses the DCP topologies that have no correct read map.

    Both gates guard a silent failure: the read map returns wrong tokens and
    HTTP 200. Removing either gate re-opens that path, so these tests exist to
    fail when one is deleted.
    """

    def _prefill_meta(self, P_TP, P_DCP):
        # Same construction as TestHandshakeValidation: a real NixlAgentMetadata
        # with a block_len that matches what _build_worker computes, so the
        # earlier block_len asserts pass and the gates under test are reached.
        p_block_len = _compute_block_len(P_TP, P_DCP)
        return _build_prefill_metadata(0, P_TP, P_DCP, p_block_len)

    @pytest.mark.parametrize("p_dcp,d_dcp", [(3, 2), (2, 3), (3, 4), (6, 4)])
    def test_non_dividing_dcp_degrees_refused(self, p_dcp, d_dcp):
        """int(seq_ratio) truncates a non-whole ratio and drops whole ranks."""
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            NeuronNixlConnectorWorker,
        )

        worker = _build_worker(0, 8 * d_dcp, d_dcp, 8 * p_dcp, p_dcp)
        with pytest.raises(RuntimeError, match="do not divide one another"):
            NeuronNixlConnectorWorker._validate_remote_agent_handshake(
                worker, self._prefill_meta(8 * p_dcp, p_dcp), 8 * p_dcp
            )

    @pytest.mark.parametrize(
        "p_dcp,d_dcp", [(1, 1), (2, 1), (2, 2), (4, 1), (4, 2), (2, 4)]
    )
    def test_dividing_dcp_degrees_admitted(self, p_dcp, d_dcp):
        """The gate must not reject a topology that has a correct map."""
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            NeuronNixlConnectorWorker,
        )

        worker = _build_worker(0, 8 * d_dcp, d_dcp, 8 * p_dcp, p_dcp)
        NeuronNixlConnectorWorker._validate_remote_agent_handshake(
            worker, self._prefill_meta(8 * p_dcp, p_dcp), 8 * p_dcp
        )

    def _make_swa(self, worker):
        """Mark one KV-cache group as sliding-window.

        _build_worker replaces each spec class with a FakeSpec, so the gate
        reads False by default. This restores a real SlidingWindowSpec class on
        one group, which is the only thing the gate inspects.
        """
        from vllm.v1.kv_cache_interface import SlidingWindowSpec

        worker.kv_cache_config.kv_cache_groups[
            0
        ].kv_cache_spec.__class__ = SlidingWindowSpec

    def test_sliding_window_with_asymmetric_dcp_refused(self):
        """The producer front-clips a sliding-window group, so element 0 of the
        remote list is the window start. Every DCP map here indexes by absolute
        block-table entry, so an asymmetric degree has no correct map."""
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            NeuronNixlConnectorWorker,
        )

        worker = _build_worker(0, 8, 1, 16, 2)
        self._make_swa(worker)
        with pytest.raises(RuntimeError, match="sliding-window model needs equal"):
            NeuronNixlConnectorWorker._validate_remote_agent_handshake(
                worker, self._prefill_meta(16, 2), 16
            )

    def test_sliding_window_with_symmetric_dcp_admitted(self):
        """Symmetric DCP is exact under a clip, so it must stay admitted.

        GPT-OSS is a sliding-window model and runs DCP=1 on both sides today.
        A gate that rejected this would break the deployed configuration.
        """
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            NeuronNixlConnectorWorker,
        )

        for dcp in (1, 2):
            worker = _build_worker(0, 8 * dcp, dcp, 8 * dcp, dcp)
            self._make_swa(worker)
            NeuronNixlConnectorWorker._validate_remote_agent_handshake(
                worker, self._prefill_meta(8 * dcp, dcp), 8 * dcp
            )

    def test_dense_model_with_asymmetric_dcp_admitted(self):
        """Only the sliding-window case is refused, not asymmetric DCP itself."""
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            NeuronNixlConnectorWorker,
        )

        worker = _build_worker(0, 8, 1, 16, 2)
        NeuronNixlConnectorWorker._validate_remote_agent_handshake(
            worker, self._prefill_meta(16, 2), 16
        )


class TestSWAHeterogeneousGroups:
    """Test that heterogeneous KV group block counts (SWA) are handled correctly.

    SWA models have multiple KV groups with different block counts:
    - Group 0 (global attention): more blocks
    - Group 1 (sliding window): fewer blocks

    The DCP logic should compute per-group index mappings independently.
    """

    @pytest.mark.parametrize("P_TP,P_DCP,D_TP,D_DCP,expected_hr", SWA_TOPOLOGIES)
    def test_swa_multi_group(self, P_TP, P_DCP, D_TP, D_DCP, expected_hr):
        num_groups = 2
        worker = _build_worker(0, D_TP, D_DCP, P_TP, P_DCP, num_groups=num_groups)
        _do_handshake(worker, P_TP, P_DCP, num_groups=num_groups)

        assert worker._remote_dcp["pfx"] > 0

        seq_ratio = P_DCP / D_DCP
        if seq_ratio > 1:
            g0_remote, g0_local = 4, int(4 * seq_ratio)
            g1_remote, g1_local = 2, int(2 * seq_ratio)
        elif seq_ratio < 1:
            g0_remote, g0_local = 8, 4
            g1_remote, g1_local = 4, 2
        else:
            g0_remote, g0_local = 4, 4
            g1_remote, g1_local = 2, 2

        actual = _run_read(
            worker,
            g0_remote,
            g0_local,
            num_groups=num_groups,
            swa_remote_blks=g1_remote,
            swa_local_blks=g1_local,
        )

        assert len(actual) > 0, "Expected at least one _read_blocks call"

        for call in actual:
            remote_ids = call["remote_block_ids"]
            local_ids = call["local_block_ids"]
            assert len(remote_ids) == num_groups, (
                f"Expected {num_groups} groups in remote_block_ids, got {len(remote_ids)}"
            )
            assert len(local_ids) == num_groups, (
                f"Expected {num_groups} groups in local_block_ids, got {len(local_ids)}"
            )
            # Each group's local and remote lists must match in length.
            for g in range(num_groups):
                assert len(remote_ids[g]) == len(local_ids[g]), (
                    f"Group {g}: remote len {len(remote_ids[g])} != "
                    f"local len {len(local_ids[g])}"
                )
            # SWA group (group 1) should have fewer blocks than global (group 0).
            assert len(local_ids[1]) <= len(local_ids[0]), (
                f"SWA group should have <= blocks than global: "
                f"group0={len(local_ids[0])}, group1={len(local_ids[1])}"
            )


# ── _send_heartbeats concurrent-registration race ─────────────────────────


def test_nixl_handshake_override_forwards_the_parent_parameters(monkeypatch):
    """The override takes ``*args`` and binds them to the parent signature, so it must forward
    every positional under the parent's own name and apply the parent's defaults."""
    import inspect

    from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
        NeuronNixlConnectorWorker,
    )

    # Locate the parent that defines the method, so a class move cannot make this patch nothing.
    parent = next(
        c for c in NeuronNixlConnectorWorker.__mro__[1:] if "_nixl_handshake" in vars(c)
    )
    parent_sig = inspect.signature(vars(parent)["_nixl_handshake"])
    positional = [
        p.name
        for p in parent_sig.parameters.values()
        if p.name != "self" and p.default is inspect.Parameter.empty
    ]
    assert positional, "the parent takes no required positional; rewrite this test"

    seen = {}

    def recorder(self, *args, **kwargs):
        seen.update(inspect.signature(recorder).bind(self, *args, **kwargs).arguments)
        return {}, 0.0

    recorder.__signature__ = parent_sig
    monkeypatch.setattr(parent, "_nixl_handshake", recorder)

    worker = object.__new__(NeuronNixlConnectorWorker)
    worker.transfer_topo = SimpleNamespace()
    # Positional, as the base calls it. A distinct value each makes a shift or a swap visible.
    args = [f"v-{name}" for name in positional]
    worker._nixl_handshake(*args)

    assert {name: seen[name] for name in positional} == dict(zip(positional, args)), (
        "the override shifted or renamed a positional on its way to the parent"
    )
    # The parent's defaults must survive ``bind`` + ``apply_defaults``.
    assert seen["remote_pp_size"] == 1
    assert seen["notif_agents_only"] is False
    with pytest.raises(TypeError):
        worker._nixl_handshake(*args, not_a_parent_parameter=1)
    # The override patches ``handshake_target_ranks`` for the call only.
    assert "handshake_target_ranks" not in worker.transfer_topo.__dict__


def test_send_heartbeats_tolerates_concurrent_agent_registration():
    """Regression: a handshake completing mid-iteration must not crash.

    ``_send_heartbeats`` iterates ``_remote_agents[engine_id]`` while the
    background handshake executor's done-callback assigns into that same dict.
    Upstream's direct ``.values()`` iteration raised "dictionary changed size
    during iteration", killing the decode EngineCore and surfacing as a 500 to
    the client (observed on tp32_dcp4 DCP DI). The override snapshots the agent
    list first; this test simulates the concurrent insert via a send_notif
    side-effect and asserts no RuntimeError escapes.
    """
    from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
        NeuronNixlConnectorWorker,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        HeartbeatInfo,
        NixlConnectorMetadata,
    )

    engine_id = "prefill-0"
    worker = object.__new__(NeuronNixlConnectorWorker)
    worker._remote_agents = defaultdict(dict)
    worker._remote_agents[engine_id] = {0: "agent-0", 1: "agent-1"}
    # Handshake already complete -> proceed to the send loop.
    worker._ensure_handshake = MagicMock(return_value=None)
    worker._hb_handshake_notif_only = True
    worker._engine_last_active = {}

    # Emulate a concurrent handshake registering a new remote rank into the
    # very dict being iterated.
    def _mutating_send_notif(agent_name, notif_msg):
        del agent_name, notif_msg
        idx = len(worker._remote_agents[engine_id])
        worker._remote_agents[engine_id][idx] = f"agent-{idx}"

    worker.nixl_wrapper = MagicMock()
    worker.nixl_wrapper.send_notif.side_effect = _mutating_send_notif

    metadata = NixlConnectorMetadata()
    metadata.heartbeat_by_engine[engine_id] = HeartbeatInfo(
        req_ids={"req-1"}, host="localhost", port=1234, tp_size=1, pp_size=2
    )

    # Must not raise "dictionary changed size during iteration".
    worker._send_heartbeats(metadata)
    # Keyword form is load-bearing: 0.29 inserted dcp_size ahead of pp_size, so a
    # positional call silently lands pp_size in dcp_size.
    worker._ensure_handshake.assert_called_once_with(
        engine_id, "localhost", 1234, 1, dcp_size=1, pp_size=2, notif_agents_only=True
    )
    assert worker.nixl_wrapper.send_notif.call_count >= 1
    # The override replaces the base method, which stamps engine activity on a
    # heartbeat; without the stamp _evict_stale_engines drops the peer.
    assert engine_id in worker._engine_last_active


def test_replaced_read_path_refreshes_engine_ttl():
    """The plugin replaces the base _read_blocks_for_req, which stamps
    _engine_last_active on every read. Without that stamp _evict_stale_engines
    tears down a live prefill engine engine_ttl seconds after its handshake."""
    worker = _build_worker(0, D_TP=8, D_DCP=1, P_TP=4, P_DCP=1)
    _do_handshake(worker, P_TP=4, P_DCP=1)
    worker._engine_last_active["pfx"] = 0.0
    assert _run_read(worker, num_remote_blks=4, num_local_blks=4)
    assert worker._engine_last_active["pfx"] > 0.0


def test_replaced_pull_peer_release_runs_plugin_cleanup():
    """The base releases, from get_transfer_results, a pull peer whose
    (host, port) now belongs to another engine. The release goes through the
    plugin's _cleanup_remote_engine, which must free the plugin-owned dlists and
    geometry so a later handshake to the same engine id rebuilds cleanly."""
    import threading

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        NixlBaseConnectorWorker,
    )

    worker = _build_worker(0, D_TP=8, D_DCP=1, P_TP=4, P_DCP=1)
    _do_handshake(worker, P_TP=4, P_DCP=1)
    worker._handshake_lock = threading.Lock()
    worker._handshake_futures = {}
    worker._recving_metadata = {}
    worker._engine_by_address = {}
    worker._engine_clock_offset = {}
    worker.tp_mappings = {}
    worker._tp_size = {"pfx": 4}
    worker._block_size = {"pfx": BLOCK_SIZE}
    worker.nixl_wrapper = MagicMock()
    # The base handshake callback publishes these; the plugin never writes them.
    worker._remote_agents["pfx"] = {0: "agent-pfx"}
    worker._remote_agents["pfx-restarted"] = {0: "agent-new"}
    worker._inverse_handle_cache["pfx"] = [101, 102]
    assert "pfx" in worker._remote_tp_size

    # The prefill restarted behind the same side-channel address.
    NixlBaseConnectorWorker._track_remote_engine_replacement(worker, "pfx", "h", 1)
    NixlBaseConnectorWorker._track_remote_engine_replacement(
        worker, "pfx-restarted", "h", 1
    )
    NixlBaseConnectorWorker._cleanup_remote_engines(worker)

    assert set(worker._remote_agents) == {"pfx-restarted"}
    for plugin_state in (
        worker._inverse_handle_cache,
        worker._remote_dcp,
        worker._remote_tp_size,
        worker._head_ratio,
        worker._tp_size,
        worker._block_size,
    ):
        assert "pfx" not in plugin_state
    released = {
        c.args[0] for c in worker.nixl_wrapper.release_dlist_handle.call_args_list
    }
    assert {101, 102} <= released
    worker.nixl_wrapper.remove_remote_agent.assert_called_once_with("agent-pfx")


def test_read_for_unpublished_engine_starts_handshake_and_posts_nothing():
    """start_load_kv calls _read_blocks_for_req for engines whose handshake has
    not finished. The replacement must hand them to the base background
    handshake instead of reading plugin geometry that does not exist yet."""
    from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
        NeuronNixlConnectorWorker,
    )

    worker = _build_worker(0, D_TP=8, D_DCP=1, P_TP=4, P_DCP=1)
    worker._background_nixl_handshake = MagicMock()
    meta = FakeReadMeta(
        remote=FakeRemoteMeta(block_ids=[[0, 1]]),
        local_physical_block_ids=[[100, 101]],
    )
    # Cold: no add_remote_agent ran.
    NeuronNixlConnectorWorker._read_blocks_for_req(worker, "req-1", meta)
    # Mid-handshake: one rank registered, the engine is not published yet.
    p_block_len = _compute_block_len(4, 1)
    NeuronNixlConnectorWorker.add_remote_agent(
        worker, _build_prefill_metadata(0, 4, 1, p_block_len), 0, 4
    )
    NeuronNixlConnectorWorker._read_blocks_for_req(worker, "req-1", meta)

    assert worker._background_nixl_handshake.call_count == 2
    for call in worker._background_nixl_handshake.call_args_list:
        assert call.args == ("req-1", "pfx", meta)
    worker._read_blocks.assert_not_called()


# ═══════════════════════════════════════════════════════════════════════════
# Handshake-ordering regression: add_remote_agent must not write _remote_agents.
# The base publishes the complete per-rank dict atomically after the background
# handshake finishes, and gates reads on `eid not in _remote_agents`. Since that
# dict is a defaultdict, an incremental write auto-vivifies the engine key and
# flips the guard True after only the first rank, so reads start mid-handshake
# and KeyError on ranks not yet registered (hit on P_TP4->D_TP8, DCP=1).
# ═══════════════════════════════════════════════════════════════════════════


# Topologies spanning split, merge, match, the production pure-TP case, and CP.
_REMOTE_AGENTS_TOPOLOGIES = [
    pytest.param(4, 1, 8, 1, id="prod-tp4-tp8-hr2-dcp1"),  # the shipped bug
    # merge at hr 0.5 with remote DCP sharding the prefill KV; the plain
    # tp8 -> tp4 dcp1 downshift is rejected at handshake validation.
    pytest.param(16, 2, 4, 1, id="merge-remote-dcp-hr0.5"),
    pytest.param(4, 1, 4, 1, id="tp4-tp4-hr1-dcp1"),  # match, no dcp
    pytest.param(4, 2, 16, 4, id="split-cp-a1"),  # split + CP
    pytest.param(16, 4, 16, 2, id="merge-cp-a1"),  # merge + seq_ratio>1
    pytest.param(16, 4, 16, 4, id="match-cp-c1"),  # match + CP
]


class TestRemoteAgentsHandshakeInvariant:
    """add_remote_agent must not populate _remote_agents (guards the race)."""

    @pytest.mark.parametrize("P_TP,P_DCP,D_TP,D_DCP", _REMOTE_AGENTS_TOPOLOGIES)
    def test_add_remote_agent_does_not_write_remote_agents(
        self, P_TP, P_DCP, D_TP, D_DCP
    ):
        """Registering one remote rank must not touch _remote_agents, or the
        defaultdict auto-vivifies the engine key and flips the completion guard
        early."""
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            NeuronNixlConnectorWorker,
        )

        worker = _build_worker(0, D_TP, D_DCP, P_TP, P_DCP)
        p_block_len = _compute_block_len(P_TP, P_DCP)

        # Register only the first remote rank, as the background handshake would.
        meta0 = _build_prefill_metadata(0, P_TP, P_DCP, p_block_len)
        returned = NeuronNixlConnectorWorker.add_remote_agent(worker, meta0, 0, P_TP)

        # Must return the agent name for the base to publish, but must not write
        # _remote_agents itself (that would flip the completion guard early).
        assert returned is not None, "add_remote_agent must return the agent name"
        assert "pfx" not in worker._remote_agents, (
            "add_remote_agent must NOT write self._remote_agents; that auto-vivifies "
            "the engine key and flips the completion guard True after the first rank"
        )

    @pytest.mark.parametrize("P_TP,P_DCP,D_TP,D_DCP", _REMOTE_AGENTS_TOPOLOGIES)
    def test_completion_guard_stays_false_until_all_ranks_registered(
        self, P_TP, P_DCP, D_TP, D_DCP
    ):
        """Register ranks one at a time and assert the completion guard stays
        False for the whole loop; the base flips it once, atomically, after."""
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            NeuronNixlConnectorWorker,
        )

        worker = _build_worker(0, D_TP, D_DCP, P_TP, P_DCP)
        p_block_len = _compute_block_len(P_TP, P_DCP)

        collected = {}
        for rank in range(P_TP):
            meta = _build_prefill_metadata(rank, P_TP, P_DCP, p_block_len)
            collected[rank] = NeuronNixlConnectorWorker.add_remote_agent(
                worker, meta, rank, P_TP
            )
            # Guard must be False mid-loop — the base has not published yet.
            assert "pfx" not in worker._remote_agents, (
                f"completion guard flipped True after registering rank {rank} "
                f"of {P_TP}; reads could start before all ranks are handshaked"
            )

        # Emulate the base's atomic publish (done_callback: _remote_agents[eid]
        # = f.result()). After this, ALL ranks are present at once.
        worker._remote_agents["pfx"] = collected
        assert set(worker._remote_agents["pfx"].keys()) == set(range(P_TP)), (
            "atomic publish must contain every registered remote rank"
        )

    @pytest.mark.parametrize("P_TP,P_DCP,D_TP,D_DCP", _REMOTE_AGENTS_TOPOLOGIES)
    def test_every_read_rank_present_after_atomic_publish(
        self, P_TP, P_DCP, D_TP, D_DCP
    ):
        """After the full handshake + atomic publish, every rank the read path
        resolves must be present in _remote_agents too, proving the CP
        send_notif path never KeyErrors without our incremental write."""
        seq_ratio = P_DCP / D_DCP
        if seq_ratio > 1:
            n_remote, n_local = 4, int(4 * seq_ratio)
        elif seq_ratio < 1:
            n_remote, n_local = 8, 4
        else:
            n_remote, n_local = 4, 4

        for d_rank in range(min(D_TP, 2)):
            w = _build_worker(d_rank, D_TP, D_DCP, P_TP, P_DCP)
            handshake = _do_handshake(w, P_TP, P_DCP)
            w._remote_agents["pfx"] = handshake  # atomic publish
            reads = _run_read(w, n_remote, n_local)
            for call in reads:
                rank = call["remote_rank"]
                assert rank in w.dst_xfer_side_handles["pfx"], (
                    f"read wants transfer handle for rank {rank} not registered"
                )
                assert rank in w._remote_agents["pfx"], (
                    f"CP send_notif would KeyError: rank {rank} requested by the "
                    f"read is absent from _remote_agents after atomic publish"
                )


# ═══════════════════════════════════════════════════════════════════════════
# Producer-side early-free (KV free-accounting)
#
# The producer must wait for exactly fan_in(R) read-done notifs before freeing a
# request's KV, where fan_in(R) = the number of decode ranks that read from (and
# therefore notify) producer rank R. The base pull_worker derives that count from
# transfer_topo.tp_ratio, which is BLIND to DCP degree / KV-head replication /
# head merge-split (and which this connector monkeypatches to 1 for the read
# path), so it frees too early (KV corruption) or never (30s lease). The fix has
# the decode compute fan_in(R) via _producer_fanin_map (replaying the exact read
# routing) and embed it in each notif; the producer frees on count >= fan_in.
#
# _fanin_oracle below is an INDEPENDENT reimplementation of the routing; these
# tests would FAIL for the old tp_ratio-based fix on replica / DCP / head-merge.
# ═══════════════════════════════════════════════════════════════════════════


def _fanin_oracle(P_TP, P_DCP, D_TP, D_DCP, num_kv_heads=NUM_KV_HEADS):
    """Independent per-producer-rank fan-in oracle (mirrors read-path routing)."""

    def kvpr(tp, dcp):
        a = tp // dcp
        return (num_kv_heads // a) if num_kv_heads >= a else 1

    hr = kvpr(P_TP, P_DCP) / kvpr(D_TP, D_DCP)
    seq = P_DCP / D_DCP
    d_repl = max(1, (D_TP // D_DCP) // num_kv_heads)
    p_repl = max(1, (P_TP // P_DCP) // num_kv_heads)
    counts = {}
    for d in range(D_TP):
        dkv = d // (D_DCP * d_repl)
        ddcp = d % D_DCP
        if hr >= 1:
            pks = [dkv // int(hr)]
        else:
            inv = int(1 / hr)
            pks = [dkv * inv + j for j in range(inv)]
        if seq > 1:
            pds = [ddcp + i * D_DCP for i in range(int(seq))]
        else:
            pds = [ddcp % P_DCP]
        for pd in pds:
            for pk in pks:
                R = pk * (P_DCP * p_repl) + pd
                counts[R] = counts.get(R, 0) + 1
    return {R: counts.get(R, 0) for R in range(P_TP)}


def _mk_decode_worker_for_fanin(P_TP, P_DCP, D_TP, D_DCP, num_kv_heads=NUM_KV_HEADS):
    """Minimal decode-side worker exposing exactly what _producer_fanin_map reads.

    Note world_size == full D_TP (production: DCP is nested within TP), which is
    what _producer_fanin_map enumerates over.
    """
    from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
        NeuronNixlConnectorWorker,
    )

    def kvpr(tp, dcp):
        a = tp // dcp
        return (num_kv_heads // a) if num_kv_heads >= a else 1

    w = object.__new__(NeuronNixlConnectorWorker)
    eid = "prefill-0"
    w._producer_fanin = {}
    w._remote_tp_size = {eid: P_TP}
    w._remote_dcp = {eid: P_DCP}
    w._head_ratio = {eid: kvpr(P_TP, P_DCP) / kvpr(D_TP, D_DCP)}
    # Equal per-rank page size => page_R = 1 (no fragment read), so the fan-in
    # replay uses the whole-block rank set (unchanged from before this feature).
    w.block_size = BLOCK_SIZE
    w._remote_prefill_bs = {eid: BLOCK_SIZE}
    w.world_size = D_TP
    w._local_dcp_size = D_DCP
    w.vllm_config = MagicMock()
    w.vllm_config.model_config.get_total_num_kv_heads.return_value = num_kv_heads
    return w, eid


# (P_TP, P_DCP, D_TP, D_DCP, num_kv_heads): shipping + replica + DCP + head-merge.
_FANIN_TOPOS = [
    (4, 1, 8, 1, 8),  # SHIPPING GPT-OSS: fan_in [2,2,2,2]
    (4, 1, 8, 1, 2),  # decode replica:   fan_in [4,0,4,0]
    (8, 1, 16, 1, 4),  # replica both:     fan_in [4,0,4,0,4,0,4,0]
    (4, 2, 8, 1, 8),  # DCP prefill->TP:  fan_in [4,4,4,4]
    (8, 1, 8, 2, 8),  # TP->DCP decode:   fan_in [2]*8
    (8, 2, 16, 2, 8),  # DCP->DCP:         fan_in [2]*8
    (8, 1, 8, 1, 8),  # equal-TP:         fan_in [1]*8
    (16, 1, 4, 1, 8),  # head-merge:       fan_in [1,0,...]
]

# HAND-DERIVED per-producer-rank fan-in (readers that notify rank R), as static
# expected data -- NOT recomputed by _fanin_oracle (a clone of the impl). These are
# the true independent anchors: a conceptual routing error present in BOTH impl and
# oracle still diverges from these fixed vectors. _producer_fanin_map returns only
# non-zero ranks, so replica/head-merge omit the 0-fan-in ranks. (Replica [4,0,4,0]
# derived by hand: H=2 heads, P has each head on 2 ranks (replica 0/1), D has each
# head on 4 ranks; every D rank reads replica-0 of its head -> P0 read by 4 D ranks,
# P2 by 4, P1/P3 by none.)
_FANIN_LITERALS = [
    ((4, 1, 8, 1, 8), {0: 2, 1: 2, 2: 2, 3: 2}),  # shipping GPT-OSS
    ((4, 1, 8, 1, 2), {0: 4, 2: 4}),  # decode replica (1,3 -> 0)
    ((8, 1, 16, 1, 4), {0: 4, 2: 4, 4: 4, 6: 4}),  # replica both
    ((4, 2, 8, 1, 8), {0: 4, 1: 4, 2: 4, 3: 4}),  # DCP prefill -> TP
    ((8, 1, 8, 2, 8), {i: 2 for i in range(8)}),  # TP -> DCP decode
    ((8, 2, 16, 2, 8), {i: 2 for i in range(8)}),  # DCP -> DCP
    ((8, 1, 8, 1, 8), {i: 1 for i in range(8)}),  # equal-TP
    ((16, 1, 4, 1, 8), {r: 1 for r in range(0, 16, 2)}),  # head-merge (odd -> 0)
]


class TestFanInStampedIntoRead:
    """The read must hand the decode-computed fan_in to the base read as
    ``expected_consumers``; the base puts it on the wire as
    ``f"{remote_request_id}:{expected_consumers}"`` and the producer frees once that
    many read-done notifs arrive. Dropping it makes every producer fall back to the
    30s lease -> the lane-cap stall. TestTopologyGrid does NOT assert
    ``expected_consumers``, so this is the sole guard for it.
    """

    def test_shipping_config_stamps_fanin_two(self):
        """SHIPPING GPT-OSS P_TP4 -> D_TP8 (head_ratio=2, DCP=1): every producer
        rank has fan_in 2. Independent of the fan-in impl (hardcoded 2), so it also
        catches a wrong fan-in value."""
        worker = _build_worker(0, D_TP=8, D_DCP=1, P_TP=4, P_DCP=1)
        _do_handshake(worker, P_TP=4, P_DCP=1)
        results = _run_read(worker, num_remote_blks=4, num_local_blks=4)
        assert len(results) > 0
        for c in results:
            assert c["expected_consumers"] == 2, (
                "read must pass the fan-in as expected_consumers (expected 2); "
                "dropping it strands the producer on the 30s lease. "
                f"got {c['expected_consumers']!r}"
            )
            assert c["remote_request_id"] == "req-1", (
                "the request id must reach the base unstamped -- the base appends "
                f"expected_consumers itself. got {c['remote_request_id']!r}"
            )

    @pytest.mark.parametrize(
        "P_TP,P_DCP,D_TP,D_DCP",
        [
            (4, 2, 16, 4),  # split + CP  -> the hr>=1 read/stamp site
            (16, 4, 4, 2),  # merge       -> the hr<1 read/stamp site
        ],
    )
    def test_stamped_fanin_matches_per_rank(self, P_TP, P_DCP, D_TP, D_DCP):
        """Both read sites (hr>=1 and hr<1) tag every read with the fan-in of
        the producer rank it targets."""
        expected = _fanin_oracle(P_TP, P_DCP, D_TP, D_DCP)
        seq_ratio = P_DCP / D_DCP
        if seq_ratio > 1:
            nr, nl = 4, int(4 * seq_ratio)
        elif seq_ratio < 1:
            nr, nl = 8, 4
        else:
            nr, nl = 4, 4
        for d_rank in range(min(D_TP, 2)):
            worker = _build_worker(d_rank, D_TP, D_DCP, P_TP, P_DCP)
            _do_handshake(worker, P_TP, P_DCP)
            results = _run_read(worker, nr, nl)
            assert len(results) > 0
            for c in results:
                R = c["remote_rank"]
                assert c["expected_consumers"] == expected[R], (
                    f"P{P_TP}/{P_DCP} D{D_TP}/{D_DCP} D-rank {d_rank} -> P rank {R}: "
                    f"expected_consumers {c['expected_consumers']!r} != {expected[R]}"
                )


class TestProducerEarlyFree:
    @pytest.mark.parametrize("P_TP,P_DCP,D_TP,D_DCP,H", _FANIN_TOPOS)
    def test_producer_fanin_map_matches_oracle(self, P_TP, P_DCP, D_TP, D_DCP, H):
        """The decode's embedded fan_in must equal the true per-producer-rank
        reader count on every topology (this is what the old tp_ratio fix got
        wrong for replica/DCP/head-merge)."""
        w, eid = _mk_decode_worker_for_fanin(P_TP, P_DCP, D_TP, D_DCP, H)
        got = w._producer_fanin_map(eid)
        exp = _fanin_oracle(P_TP, P_DCP, D_TP, D_DCP, H)
        for R in range(P_TP):
            assert got.get(R, 0) == exp[R], (
                f"topology {P_TP}/{P_DCP}x{D_TP}/{D_DCP} H{H} rank {R}: "
                f"fan_in got {got.get(R, 0)} expected {exp[R]}"
            )
        assert w._producer_fanin_map(eid) is got  # cached

    def test_shipping_config_fanin_is_two(self):
        w, eid = _mk_decode_worker_for_fanin(4, 1, 8, 1, 8)
        assert w._producer_fanin_map(eid) == {0: 2, 1: 2, 2: 2, 3: 2}

    @pytest.mark.parametrize("topo,expected", _FANIN_LITERALS)
    def test_producer_fanin_map_matches_hand_derived_literals(self, topo, expected):
        """Independent anchor: assert _producer_fanin_map against HAND-DERIVED
        fan-in vectors, not _fanin_oracle (which is a line-for-line clone of the
        impl, so test_producer_fanin_map_matches_oracle only catches refactor
        typos). Covers the replica / DCP / head-merge rows that GROUND_TRUTH
        (H=8, DCP>=2) never reaches; a conceptual routing error shared by impl and
        oracle diverges from these fixed literals and is caught here."""
        w, eid = _mk_decode_worker_for_fanin(*topo)
        assert w._producer_fanin_map(eid) == expected


class TestUpstreamNixlContract:
    """Pin the base vLLM (v0.24.0) NIXL surface that fix#3's early-free protocol
    depends on. The read tests mock _read_blocks, so they never meet the base at the
    wire seam: these contracts fail FAST if a vLLM upgrade breaks it, instead of
    silently reverting the producer to the 30s lease (the lane-cap stall)."""

    def test_base_read_blocks_appends_expected_consumers_to_notif(self):
        """THE SEAM: the decode passes the per-rank fan_in as expected_consumers and
        base NixlPullConnectorWorker._read_blocks appends it, so the wire notif is
        'req:fan_in'. If base drops that append or reverts to world_size, the
        producer counts against the wrong target -> never early-frees -> lease-only."""
        import inspect

        from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
            NixlPullConnectorWorker,
        )

        src = inspect.getsource(NixlPullConnectorWorker._read_blocks)
        assert 'f"{remote_request_id}:{expected_consumers}"' in src, (
            "base NixlPullConnectorWorker._read_blocks no longer appends "
            "expected_consumers to remote_request_id -> the decode-computed fan-in "
            "no longer reaches the producer -> early-free reverts to the 30s lease"
        )

    def test_base_frees_on_expected_consumer_count(self):
        """The other half of the seam, now base-owned: base must keep counting
        read-done notifs against the expected_consumers it parsed off the wire. If
        it reverts to deriving the target from tp_ratio/world_size, the DCP /
        KV-head-replica / head-split topologies free too early or never."""
        import inspect

        from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
            NixlBaseConnectorWorker,
        )
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
            NixlPullConnectorWorker,
        )

        assert hasattr(NixlPullConnectorWorker, "_handle_heartbeat")
        notifs_src = inspect.getsource(NixlPullConnectorWorker._get_new_notifs)
        assert "expected_consumer_notifications_by_req" in notifs_src, (
            "base _get_new_notifs no longer frees on the wire-carried "
            "expected_consumers -> the per-rank fan-in is ignored again"
        )
        base_init = inspect.getsource(NixlBaseConnectorWorker.__init__)
        for attr in (
            "_reqs_to_send",
            "_reqs_to_process",
            "consumer_notification_counts_by_req",
            "expected_consumer_notifications_by_req",
        ):
            assert attr in base_init, (
                f"base NixlBaseConnectorWorker no longer initializes {attr} -> the "
                "early-free accounting this plugin relies on has moved"
            )

    def test_issue_read_kwargs_bind_to_base_read_blocks(self):
        """The read tests mock _read_blocks, so pin the exact kwargs _issue_read
        sends against the real base signature: vLLM 0.30 added the required
        local_dram_handle and awaiting_kvs, and a missing or renamed argument
        would only surface as a TypeError on the first decode-side READ."""
        import inspect

        from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
            NixlPullConnectorWorker,
        )

        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            NeuronNixlConnectorWorker,
        )

        captured = {}
        worker = object.__new__(NeuronNixlConnectorWorker)
        worker._read_blocks = lambda **kw: captured.update(kw) or False
        meta = FakeReadMeta(awaiting_kvs=False)
        posted = worker._issue_read(
            meta,
            3,
            read_spec=None,
            dst_engine_id="e",
            request_id="r",
            remote_request_id="r",
            local_xfer_side_handle=0,
            remote_xfer_side_handle=0,
        )
        assert posted is False
        assert captured["expected_consumers"] == 3
        assert captured["awaiting_kvs"] is False
        assert captured["local_dram_handle"] is None
        inspect.signature(NixlPullConnectorWorker._read_blocks).bind(None, **captured)


# ═══════════════════════════════════════════════════════════════════════════
# GK stacked-decode registration (Fix for the DI empty-KV bug)
#
# The GK decode allocates ONE contiguous kv_stack [2, group_size, nb, ...] and
# hands the connector per-layer views kv_stack[:, i]. The Neuron
# register_kv_caches registers each per-buffer K/V slab as its own region
# (2*group_size regions, block_len = per-buffer-block bytes, head_ratio=1),
# matching what a native per-layer prefill of the same model registers. A
# packed single-region registration (upstream's shortcut for shared-storage
# caches) would use the wrong stride for this K/V- and buffer-major layout and
# the decode would read zeros. These CPU tests pin the region count, uniform
# block_len, and byte offsets through the real register_kv_caches path.
# ═══════════════════════════════════════════════════════════════════════════
import torch


def _make_gk_decode_worker(group_size, num_blocks, block, d, gk_decode, is_producer):
    """Bare NeuronNixlConnectorWorker wired just enough to drive the full
    register_kv_caches K/V-slab loop on CPU (no NIXL RDMA, no hardware)."""
    from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
        NeuronNixlConnectorWorker,
    )

    w = object.__new__(NeuronNixlConnectorWorker)
    w.tp_rank = 0
    w.world_size = 8
    w.block_size = block
    w.engine_id = "decode-0"
    w.use_mla = False
    w._has_mamba = False
    w.use_host_buffer = False
    w.kv_buffer_device = "cpu"
    w.num_blocks = num_blocks
    w.backend_name = "neuron"
    w.kv_cache_layout = "HND"
    w._mamba_ssm_size = None
    w._physical_blocks_per_logical_kv_block = 1
    w.pp_size = 1
    w.block_len_per_layer = []
    w.block_stride_per_layer = []
    w._region_is_mla = []
    w._registered_descs = []
    w.src_xfer_handles_by_block_size = {}
    w.src_blocks_data = None
    w.dst_num_blocks = {}
    # vLLM 0.30 base __init__ state (#53780) read by _read_blocks.
    w.dst_region_num_blocks = {}
    w.dst_region_group_ids = {}
    w.dst_uses_region_group_mapping = {}
    w.dst_region_mem_types = {}
    w.kv_caches_base_addr = defaultdict(dict)

    # Per-layer specs: register_kv_caches reads page_size_bytes (K+V bytes
    # per block) for each layer named in the kv_caches dict.
    per_slab_block_bytes = 1 * block * d  # int8: kv_per_rank=1
    w._layer_specs = {
        f"layers.{i}.self_attn": SimpleNamespace(
            page_size_bytes=2 * per_slab_block_bytes
        )
        for i in range(group_size)
    }

    # Config surface used by TransferTopology + handshake metadata.
    w.vllm_config = MagicMock()
    w.vllm_config.additional_config = {"neuron_config": {"gk_decode": gk_decode}}
    w.vllm_config.model_config.get_total_num_kv_heads.return_value = 1
    w.vllm_config.parallel_config.decode_context_parallel_size = 1
    w.model_config = w.vllm_config.model_config
    w.kv_transfer_config = MagicMock()
    w.kv_transfer_config.kv_role = "kv_producer" if is_producer else "kv_consumer"
    w.attn_backends = [_FakeHNDAttnBackend]

    w.kv_cache_config = MagicMock()
    w.kv_cache_config.kv_cache_tensors = [MagicMock() for _ in range(group_size)]

    # Local xfer + NIXL RDMA are mocked; we assert on the desc payloads.
    w.register_local_xfer_handler = MagicMock(return_value=(1, []))
    nixl = MagicMock()
    nixl.get_reg_descs.side_effect = lambda cdata, mt: cdata  # passthrough
    nixl.get_agent_metadata.return_value = b""
    w.nixl_wrapper = nixl
    w.nixl_memory_type = "VRAM"
    w.nixl_backends = ["UCX"]
    return w


class _FakeHNDAttnBackend:
    @staticmethod
    def get_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size):
        # One K (or V) slab, blocks-first HND -- mirrors the real Neuron
        # backend contract the TransferTopology layout probe validates.
        return (num_blocks, num_kv_heads, block_size, head_size)

    @staticmethod
    def get_name():
        return "CUSTOM"


def _build_stacked_views(group_size, num_blocks, block, d, packed):
    """Mirror _initialize_stacked_kv_cache: one kv_stack storage, per-layer
    views kv_stack[:, i]; K reshaped by a trailing .view when packed."""
    kv_stack = torch.zeros(2, group_size, num_blocks, 1, block, d, dtype=torch.int8)
    kv_caches = {}
    for i in range(group_size):
        full = kv_stack[:, i]  # (2, nb, 1, block, d) — what the connector sees
        kv_caches[f"layers.{i}.self_attn"] = full
    return kv_stack, kv_caches


class TestGkPerBufferRegistration:
    """GK stacked-decode KV caches register through the generic
    register_kv_caches K/V-slab loop. The per-layer views into the single
    kv_stack storage must produce the same per-buffer K/V regions a native
    per-layer model registers: one K region + one V region per buffer, in
    encounter order, with per-buffer-block block_len."""

    GROUP_SIZE = 6
    NUM_BLOCKS = 4
    BLOCK = 16
    D = 8

    def _register(self, is_producer=False):
        from unittest.mock import patch

        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            NeuronNixlConnectorWorker,
        )

        w = _make_gk_decode_worker(
            self.GROUP_SIZE,
            self.NUM_BLOCKS,
            self.BLOCK,
            self.D,
            gk_decode=True,
            is_producer=is_producer,
        )
        kv_stack, kv_caches = _build_stacked_views(
            self.GROUP_SIZE, self.NUM_BLOCKS, self.BLOCK, self.D, packed=False
        )
        # The registration tail builds NIXL handshake metadata via
        # compute_nixl_compatibility_hash + msgpack. Those touch mocked config,
        # so stub them -- these tests assert on the REGISTRATION (regions /
        # block_len / addresses), which all happens before the metadata encode.
        with (
            patch(
                "vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata."
                "compute_nixl_compatibility_hash",
                return_value="test_hash",
            ),
            patch("msgspec.msgpack.Encoder") as enc,
        ):
            enc.return_value.encode.return_value = b""
            NeuronNixlConnectorWorker.register_kv_caches(w, kv_caches)
        return w, kv_stack, kv_caches

    def test_compat_hash_receives_transfer_mode(self):
        # The override replaces the base register_kv_caches, so it must pass
        # the connector transfer mode into the compatibility hash itself; a
        # missing kwarg silently falls back to the "pull" default and a
        # push-mode connector would compute a hash that matches a pull peer.
        from unittest.mock import patch

        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            NeuronNixlConnectorWorker,
        )

        w = _make_gk_decode_worker(
            self.GROUP_SIZE,
            self.NUM_BLOCKS,
            self.BLOCK,
            self.D,
            gk_decode=True,
            is_producer=False,
        )
        _, kv_caches = _build_stacked_views(
            self.GROUP_SIZE, self.NUM_BLOCKS, self.BLOCK, self.D, packed=False
        )
        with (
            patch(
                "vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata."
                "compute_nixl_compatibility_hash",
                return_value="test_hash",
            ) as compat,
            patch("msgspec.msgpack.Encoder") as enc,
        ):
            enc.return_value.encode.return_value = b""
            NeuronNixlConnectorWorker.register_kv_caches(w, kv_caches)
        assert compat.call_args.kwargs["transfer_mode"] == w._TRANSFER_MODE

    def test_decode_gk_registers_per_buffer_not_packed(self):
        w, kv_stack, kv_caches = self._register()
        # 2 regions per buffer (K + V), NOT 1 packed region.
        assert w.num_regions == 2 * self.GROUP_SIZE
        # Uniform per-buffer block_len = one block's bytes = 1*block*d (int8).
        expected_block_len = 1 * self.BLOCK * self.D
        assert set(w.block_len_per_layer) == {expected_block_len}
        assert w.num_descs == w.num_regions * self.NUM_BLOCKS

    def test_region_base_addresses_match_per_half_views(self):
        w, kv_stack, kv_caches = self._register()
        # The registered base addresses must be exactly the per-buffer K/V
        # view data_ptrs, in encounter order (K then V per layer).
        expected = []
        for full in kv_caches.values():
            expected.append(full[0].data_ptr())  # K
            expected.append(full[1].data_ptr())  # V
        got = w.kv_caches_base_addr[w.engine_id][w.tp_rank]
        assert got == expected

    def test_registered_regions_are_contiguous_slabs(self):
        w, kv_stack, kv_caches = self._register()
        # Every registered region must span exactly num_blocks * block_len
        # bytes starting at its slab base (single contiguous span per slab).
        expected_block_len = 1 * self.BLOCK * self.D
        regions = w._registered_descs[0]  # get_reg_descs passthrough
        assert len(regions) == 2 * self.GROUP_SIZE
        for base_addr, size_bytes, _device_id, _ in regions:
            assert size_bytes == self.NUM_BLOCKS * expected_block_len


# Stand-ins for nixlBind's nixl_thread_sync_t members.
SYNC_NONE, SYNC_STRICT, SYNC_RW = "NONE", "STRICT", "RW"


class TestNixlProgressThreadDelay:
    """The delay must reach NIXL's config, and must be OFF unless a test opts in.

    NIXL defaults pthrDelay to 0, so its progress thread never sleeps: 0.998 cores on an idle
    agent, ~128 cores at DP16 x TP8. This reaches into a third-party binding, so it is opt-in.
    """

    DELAY_US = 250

    @staticmethod
    def _fake_nixl(monkeypatch):
        """Install a stand-in nixl._api whose agent records the config it was given."""
        import sys
        from types import ModuleType, SimpleNamespace

        built = []

        class FakeAgent:
            def __init__(self, name, config):
                built.append(
                    SimpleNamespace(
                        name=name,
                        pthr_delay=config.pthrDelay,
                        sync_mode=getattr(config, "syncMode", None),
                    )
                )

        api = ModuleType("nixl._api")
        api.nixlBind = SimpleNamespace(
            nixlAgent=FakeAgent,
            NIXL_THREAD_SYNC_NONE=SYNC_NONE,
            NIXL_THREAD_SYNC_STRICT=SYNC_STRICT,
            NIXL_THREAD_SYNC_RW=SYNC_RW,
        )
        package = ModuleType("nixl")
        package._api = api
        monkeypatch.setitem(sys.modules, "nixl", package)
        monkeypatch.setitem(sys.modules, "nixl._api", api)
        return api, built, FakeAgent

    @staticmethod
    def _set_delay(monkeypatch, value, sync_rw=False):
        # Set the variables, not envs attributes: envs reads lazily through __getattr__, so
        # monkeypatch.setattr would restore the value it read as a real attribute and shadow
        # the variable for every later test in the session.
        monkeypatch.setenv("VLLM_NEURON_NIXL_PROGRESS_THREAD_DELAY_US", str(value))
        monkeypatch.setenv("VLLM_NEURON_NIXL_THREAD_SYNC_RW", "1" if sync_rw else "0")

    def test_with_both_overrides_off_the_binding_is_untouched(self, monkeypatch):
        """With the delay at 0 and the sync override off, NIXL's own config stands."""
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            _nixl_agent_config_overrides,
        )

        api, built, fake_agent_cls = self._fake_nixl(monkeypatch)
        self._set_delay(monkeypatch, 0)
        with _nixl_agent_config_overrides():
            assert api.nixlBind.nixlAgent is fake_agent_cls
            api.nixlBind.nixlAgent("agent-0", SimpleNamespace(pthrDelay=0))
        assert [entry.pthr_delay for entry in built] == [0], (
            "NIXL's own default must stand"
        )

    def test_a_negative_value_is_also_off(self, monkeypatch):
        """Only a positive delay enables it, so a stray -1 cannot half-enable the override."""
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            _nixl_agent_config_overrides,
        )

        api, _, fake_agent_cls = self._fake_nixl(monkeypatch)
        self._set_delay(monkeypatch, -1)
        with _nixl_agent_config_overrides():
            assert api.nixlBind.nixlAgent is fake_agent_cls

    def test_when_enabled_the_delay_reaches_the_agent_config(self, monkeypatch):
        """The agent must be built with our delay, not NIXL's 0."""
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            _nixl_agent_config_overrides,
        )

        api, built, _ = self._fake_nixl(monkeypatch)
        self._set_delay(monkeypatch, self.DELAY_US)
        with _nixl_agent_config_overrides():
            api.nixlBind.nixlAgent("agent-0", SimpleNamespace(pthrDelay=0))
        assert [entry.pthr_delay for entry in built] == [self.DELAY_US]

    def test_the_override_is_removed_on_exit(self, monkeypatch):
        """An agent another component builds later must be untouched."""
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            _nixl_agent_config_overrides,
        )

        api, _, fake_agent_cls = self._fake_nixl(monkeypatch)
        self._set_delay(monkeypatch, self.DELAY_US)
        with _nixl_agent_config_overrides():
            assert api.nixlBind.nixlAgent is not fake_agent_cls
        assert api.nixlBind.nixlAgent is fake_agent_cls

    def test_the_override_is_removed_after_an_exception(self, monkeypatch):
        """A failure inside the block must not leave the binding replaced."""
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            _nixl_agent_config_overrides,
        )

        api, _, fake_agent_cls = self._fake_nixl(monkeypatch)
        self._set_delay(monkeypatch, self.DELAY_US)
        with pytest.raises(ValueError):
            with _nixl_agent_config_overrides():
                raise ValueError("the base worker failed")
        assert api.nixlBind.nixlAgent is fake_agent_cls

    def test_a_missing_nixl_does_not_raise(self, monkeypatch):
        """CPU mode has no NIXL, and the caller must still run."""
        import sys

        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            _nixl_agent_config_overrides,
        )

        self._set_delay(monkeypatch, self.DELAY_US)
        monkeypatch.setitem(sys.modules, "nixl", None)
        entered = False
        with _nixl_agent_config_overrides():
            entered = True
        assert entered

    def test_building_no_agent_is_reported(self, monkeypatch, caplog):
        """If upstream stops building the agent here, the override silently stops applying."""
        import logging

        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            _nixl_agent_config_overrides,
        )

        self._fake_nixl(monkeypatch)
        self._set_delay(monkeypatch, self.DELAY_US)
        with caplog.at_level(logging.WARNING):
            with _nixl_agent_config_overrides():
                pass
        assert "did NOT take effect" in caplog.text

    def test_the_env_var_is_registered_and_defaults_to_off(self):
        """Reading it must not raise, and the shipped default must be off."""
        from vllm_neuron import envs

        assert envs.VLLM_NEURON_NIXL_PROGRESS_THREAD_DELAY_US == 0


class TestNixlThreadSyncRW:
    """The agent must be built with NIXL_THREAD_SYNC_RW unless NIXL already picked a mode.

    With NONE, the handshake thread's loadRemoteMD rehashes the remote-agent map while the main
    thread's postXferReq (GIL released) reads it: NIXL_ERR_NOT_FOUND, or a segfault in
    std::unordered_map::find. Seen as a dead decode engine in the GPT-OSS 120B DI throughput run.
    """

    _fake_nixl = staticmethod(TestNixlProgressThreadDelay._fake_nixl)
    _set = staticmethod(TestNixlProgressThreadDelay._set_delay)

    def test_none_becomes_rw(self, monkeypatch):
        """The base worker passes no sync_mode, so NIXL's NONE must be raised to RW."""
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            _nixl_agent_config_overrides,
        )

        api, built, _ = self._fake_nixl(monkeypatch)
        self._set(monkeypatch, 0, sync_rw=True)
        with _nixl_agent_config_overrides():
            api.nixlBind.nixlAgent(
                "agent-0", SimpleNamespace(pthrDelay=0, syncMode=SYNC_NONE)
            )
        assert [entry.sync_mode for entry in built] == [SYNC_RW]
        assert [entry.pthr_delay for entry in built] == [0], (
            "the delay stays off unless it is set"
        )

    def test_a_mode_nixl_picked_is_kept(self, monkeypatch):
        """With a listen thread NIXL picks STRICT, which is already safe: leave it."""
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            _nixl_agent_config_overrides,
        )

        api, built, _ = self._fake_nixl(monkeypatch)
        self._set(monkeypatch, 0, sync_rw=True)
        with _nixl_agent_config_overrides():
            api.nixlBind.nixlAgent(
                "agent-0", SimpleNamespace(pthrDelay=0, syncMode=SYNC_STRICT)
            )
        assert [entry.sync_mode for entry in built] == [SYNC_STRICT]

    def test_off_keeps_none(self, monkeypatch):
        """The env var is the documented way back to NIXL's default."""
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            _nixl_agent_config_overrides,
        )

        api, built, fake_agent_cls = self._fake_nixl(monkeypatch)
        self._set(monkeypatch, 0, sync_rw=False)
        with _nixl_agent_config_overrides():
            assert api.nixlBind.nixlAgent is fake_agent_cls
            api.nixlBind.nixlAgent(
                "agent-0", SimpleNamespace(pthrDelay=0, syncMode=SYNC_NONE)
            )
        assert [entry.sync_mode for entry in built] == [SYNC_NONE]

    def test_both_overrides_apply_together(self, monkeypatch):
        """A performance run sets the delay; the sync override must still apply."""
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            _nixl_agent_config_overrides,
        )

        api, built, _ = self._fake_nixl(monkeypatch)
        self._set(monkeypatch, TestNixlProgressThreadDelay.DELAY_US, sync_rw=True)
        with _nixl_agent_config_overrides():
            api.nixlBind.nixlAgent(
                "agent-0", SimpleNamespace(pthrDelay=0, syncMode=SYNC_NONE)
            )
        assert [(e.pthr_delay, e.sync_mode) for e in built] == [
            (TestNixlProgressThreadDelay.DELAY_US, SYNC_RW)
        ]

    def test_a_nixl_without_rw_does_not_raise(self, monkeypatch, caplog):
        """An older NIXL without the RW mode must still build its agent, with a warning."""
        import logging

        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            _nixl_agent_config_overrides,
        )

        api, _, fake_agent_cls = self._fake_nixl(monkeypatch)
        del api.nixlBind.NIXL_THREAD_SYNC_RW
        self._set(monkeypatch, 0, sync_rw=True)
        entered = False
        with caplog.at_level(logging.WARNING):
            with _nixl_agent_config_overrides():
                entered = True
                assert api.nixlBind.nixlAgent is fake_agent_cls
        assert entered
        assert "no NIXL_THREAD_SYNC_RW" in caplog.text

    def test_a_nixl_without_rw_still_gets_the_delay(self, monkeypatch):
        """Losing the sync override must not also drop an opted-in delay."""
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            _nixl_agent_config_overrides,
        )

        api, built, _ = self._fake_nixl(monkeypatch)
        del api.nixlBind.NIXL_THREAD_SYNC_RW
        self._set(monkeypatch, TestNixlProgressThreadDelay.DELAY_US, sync_rw=True)
        with _nixl_agent_config_overrides():
            api.nixlBind.nixlAgent(
                "agent-0", SimpleNamespace(pthrDelay=0, syncMode=SYNC_NONE)
            )
        assert [(e.pthr_delay, e.sync_mode) for e in built] == [
            (TestNixlProgressThreadDelay.DELAY_US, SYNC_NONE)
        ]


class TestNixlDelayStaysWired:
    """The delay must keep wrapping super().__init__(), or it silently stops applying.

    NIXL builds the agent, and starts the progress thread, inside the base worker's __init__.
    If the `with` block is removed or moved after that call, nothing raises and no answer
    changes: every rank just goes back to holding a core. Assert the structure.
    """

    @staticmethod
    def _connector_init_node():
        import ast
        import inspect

        from vllm_neuron.vllm.kv_connector import neuron_nixl_connector

        tree = ast.parse(inspect.getsource(neuron_nixl_connector))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ClassDef)
                and node.name == "NeuronNixlConnectorWorker"
            ):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                        return item
        raise AssertionError("NeuronNixlConnectorWorker.__init__ was not found")

    def test_super_init_runs_inside_the_delay_block(self):
        """The agent is built inside super().__init__(), so the delay must already be set."""
        import ast

        init = self._connector_init_node()
        for node in ast.walk(init):
            if isinstance(node, ast.With) and any(
                isinstance(item.context_expr, ast.Call)
                and getattr(item.context_expr.func, "id", None)
                == "_nixl_agent_config_overrides"
                for item in node.items
            ):
                calls = [
                    inner
                    for inner in ast.walk(node)
                    if isinstance(inner, ast.Call)
                    and isinstance(inner.func, ast.Attribute)
                    and inner.func.attr == "__init__"
                ]
                assert calls, "super().__init__() must be inside the delay block"
                return
        raise AssertionError("__init__ does not use _nixl_agent_config_overrides")

    def test_the_delay_takes_no_argument(self):
        """The delay comes from the env var, so a literal at the call site would drift from it."""
        import ast

        init = self._connector_init_node()
        for node in ast.walk(init):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", None) == "_nixl_agent_config_overrides"
            ):
                assert not node.args and not node.keywords
                return
        raise AssertionError("_nixl_agent_config_overrides is not called in __init__")


class TestNixlDelaySwapIsSerialised:
    """The process-global swap must be serialised, and must always restore the original.

    This caught a real defect: capturing the original OUTSIDE the lock let a second thread
    record the first thread's wrapper as its own original, so restoring it left the binding
    wrapped for the life of the process and every later agent was built through a stale
    wrapper. Both assertions below fail on that version.
    """

    def test_concurrent_use_serialises_and_restores_exactly(self, monkeypatch):
        import sys
        import threading
        import time
        from types import ModuleType, SimpleNamespace

        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            _nixl_agent_config_overrides,
        )

        class FakeAgent:
            def __init__(self, name, config):
                pass

        api = ModuleType("nixl._api")
        api.nixlBind = SimpleNamespace(
            nixlAgent=FakeAgent,
            NIXL_THREAD_SYNC_NONE=SYNC_NONE,
            NIXL_THREAD_SYNC_STRICT=SYNC_STRICT,
            NIXL_THREAD_SYNC_RW=SYNC_RW,
        )
        package = ModuleType("nixl")
        package._api = api
        monkeypatch.setitem(sys.modules, "nixl", package)
        monkeypatch.setitem(sys.modules, "nixl._api", api)
        # Opt in to the delay too, so the swap holds with both overrides set.
        monkeypatch.setenv("VLLM_NEURON_NIXL_PROGRESS_THREAD_DELAY_US", "250")
        monkeypatch.setenv("VLLM_NEURON_NIXL_THREAD_SYNC_RW", "1")

        counter_lock = threading.Lock()
        state = {"inside": 0, "peak": 0}
        errors: list[str] = []

        def worker():
            try:
                for _ in range(20):
                    with _nixl_agent_config_overrides():
                        with counter_lock:
                            state["inside"] += 1
                            state["peak"] = max(state["peak"], state["inside"])
                        time.sleep(0.001)
                        with counter_lock:
                            state["inside"] -= 1
            except Exception as exc:  # pragma: no cover - reported, not swallowed
                errors.append(repr(exc))

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
            assert not thread.is_alive(), (
                "a worker did not finish, so the lock deadlocked"
            )
        assert not errors, errors
        assert state["peak"] == 1, (
            f"{state['peak']} blocks were active at once; the swap is not serialised"
        )
        assert api.nixlBind.nixlAgent is FakeAgent, (
            "the binding must be restored to the exact original object"
        )


class TestMixedGroupBlockSizes:
    """A hybrid model can give its KV-cache groups different block sizes at one
    page length (Gemma4: a 32-token SWA page and a 16-token global page of equal
    bytes, or 64 and 32 at --block-size 32). Registration must accept that, and
    the handshake must accept only a peer with the same geometry."""

    NUM_BLOCKS = 4
    BLOCK = 16
    D = 8

    def _register(self, group_block_sizes, kv_caches=None, page_bytes=None):
        from unittest.mock import patch

        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            NeuronNixlConnectorWorker,
        )

        w = _make_gk_decode_worker(
            2, self.NUM_BLOCKS, self.BLOCK, self.D, gk_decode=False, is_producer=True
        )
        w.kv_cache_config.transfer_groups = [
            SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=bs))
            for bs in group_block_sizes
        ]
        if kv_caches is None:
            _, kv_caches = _build_stacked_views(
                2, self.NUM_BLOCKS, self.BLOCK, self.D, packed=False
            )
        if page_bytes is not None:
            w._layer_specs = {
                name: SimpleNamespace(page_size_bytes=pb)
                for name, pb in zip(kv_caches, page_bytes)
            }
        with (
            patch(
                "vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata."
                "compute_nixl_compatibility_hash",
                return_value="test_hash",
            ),
            patch("msgspec.msgpack.Encoder") as enc,
        ):
            enc.return_value.encode.return_value = b""
            NeuronNixlConnectorWorker.register_kv_caches(w, kv_caches)
        return w

    def test_mixed_block_sizes_at_one_page_length_register(self):
        w = self._register([64, 32])
        assert w._group_block_sizes == [32, 64]
        assert set(w.block_len_per_layer) == {self.BLOCK * self.D}
        assert w.num_descs == w.num_regions * self.NUM_BLOCKS

    def test_unequal_slabs_still_raise(self):
        # Hybrid manager off: each layer has its own tensor, and the global slab
        # is twice the SWA slab.
        kv_caches = {
            "layers.0.self_attn": torch.zeros(
                2, self.NUM_BLOCKS, 1, self.BLOCK, self.D, dtype=torch.int8
            ),
            "layers.1.self_attn": torch.zeros(
                2, self.NUM_BLOCKS, 1, self.BLOCK, 2 * self.D, dtype=torch.int8
            ),
        }
        page = 2 * self.BLOCK * self.D
        with pytest.raises(AssertionError, match="same size"):
            self._register([16], kv_caches=kv_caches, page_bytes=[page, 2 * page])

    def _meta(self, w, block_size=None, block_len=None, dcp=1):
        n = len(w.block_len_per_layer)
        bl = w.block_len_per_layer[0] if block_len is None else block_len
        return SimpleNamespace(
            kv_caches_base_addr=[0] * n,
            block_lens=[bl] * n,
            block_size=w.block_size if block_size is None else block_size,
            dcp_size=dcp,
        )

    def _validate(self, w, meta):
        from vllm_neuron.vllm.kv_connector.neuron_nixl_connector import (
            NeuronNixlConnectorWorker,
        )

        w.transfer_topo = MagicMock()
        w._local_dcp_size = 1
        NeuronNixlConnectorWorker._validate_remote_agent_handshake(
            w, meta, w.world_size
        )

    def test_handshake_accepts_a_matched_peer(self):
        w = self._register([32, 64])
        self._validate(w, self._meta(w))

    @pytest.mark.parametrize(
        "change",
        [{"block_size": 32}, {"block_len": 64}, {"dcp": 2}],
        ids=["block_size", "block_len", "dcp"],
    )
    def test_handshake_refuses_a_different_peer(self, change):
        w = self._register([32, 64])
        with pytest.raises(RuntimeError, match="more than one block size"):
            self._validate(w, self._meta(w, **change))

    def test_single_block_size_keeps_the_old_handshake(self):
        # One group block size: the mixed-size guard does not apply, so a peer
        # with another block size reaches the existing checks.
        w = self._register([16])
        assert w._group_block_sizes == [16]
        self._validate(w, self._meta(w, block_size=32))
