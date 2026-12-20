# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Qwen4 Compressed Key-Block Sparse Attention Indexer on ModuleV3."""

from __future__ import annotations

import math

from max import functional as F
from max.dtype import DType
from max.nn import Linear, Module
from max.tensor import Tensor

from .norm import Qwen4RMSNorm

__all__ = ["Qwen4QSAIndexer"]


class Qwen4QSAIndexer(Module[[Tensor, Tensor], tuple[Tensor, Tensor]]):
    """Computes compressed key-block relevance scores for Qwen4 sparse attention.

    Matches ``Qwen4MoeTextQSAIndexer``'s weight names (``index_qk_proj``,
    ``q_layernorm``, ``k_layernorm``).
    """

    def __init__(
        self,
        *,
        hidden_size: int = 2048,
        indexer_n_heads: int = 4,
        indexer_kv_heads: int = 1,
        indexer_head_dim: int = 128,
        rms_norm_eps: float = 1e-6,
        dtype: DType = DType.bfloat16,
    ) -> None:
        self.n_heads = indexer_n_heads
        self.kv_heads = indexer_kv_heads
        self.head_dim = indexer_head_dim
        self.q_dim = indexer_n_heads * indexer_head_dim
        self.k_dim = indexer_kv_heads * indexer_head_dim

        self.index_qk_proj = Linear(
            hidden_size, self.q_dim + self.k_dim, bias=False
        )
        self.q_layernorm = Qwen4RMSNorm(
            indexer_head_dim, eps=rms_norm_eps, dtype=dtype
        )
        self.k_layernorm = Qwen4RMSNorm(
            indexer_head_dim, eps=rms_norm_eps, dtype=dtype
        )

    def forward(
        self, hidden_states: Tensor, cached_comp_k: Tensor
    ) -> tuple[Tensor, Tensor]:
        t_dim = hidden_states.shape[0]
        qk = self.index_qk_proj(hidden_states)
        q_raw, k_raw = F.split(qk, [self.q_dim, self.k_dim], axis=-1)

        q = self.q_layernorm(
            q_raw.reshape((t_dim, self.n_heads, self.head_dim))
        )
        k_normed = self.k_layernorm(k_raw.reshape((t_dim, self.head_dim)))

        inv_scale = Tensor.full(
            [1],
            1.0 / math.sqrt(float(self.head_dim)),
            dtype=DType.float32,
            device=hidden_states.device,
        )
        scores_3d = (
            q.cast(DType.float32)
            @ F.transpose(cached_comp_k.cast(DType.float32), 0, 1)
        ) * inv_scale
        block_scores = F.squeeze(F.mean(scores_3d, axis=1), axis=1)
        return block_scores, k_normed
