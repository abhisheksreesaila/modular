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
"""Qwen4 Per-Layer N-gram Embedding (PLE) gating & causal conv1d on ModuleV3."""

from __future__ import annotations

import math

from max import functional as F
from max.dtype import DType
from max.nn import Linear, Module
from max.tensor import Tensor

from .norm import Qwen4RMSNorm

__all__ = ["Qwen4PLELayer"]


class Qwen4PLELayer(Module[[Tensor, Tensor, Tensor], Tensor]):
    """Injects hashed 3-gram features into all ``hc_count`` residual streams.

    Matches ``Qwen4MoeTextPLELayer``'s weight names (``key_proj``,
    ``value_proj``, ``norm_key``, ``norm_query``, ``norm_conv``, ``conv1d``).
    """

    def __init__(
        self,
        *,
        hidden_size: int = 2048,
        hc_count: int = 4,
        ple_embed_dim: int = 2048,
        conv_kernel_size: int = 4,
        rms_norm_eps: float = 1e-6,
        dtype: DType = DType.bfloat16,
    ) -> None:
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        self.hc_hidden_size = hc_count * hidden_size
        self.conv_kernel_size = conv_kernel_size

        self.key_proj = Linear(ple_embed_dim, self.hc_hidden_size, bias=False)
        self.value_proj = Linear(ple_embed_dim, hidden_size, bias=False)
        self.norm_key = Qwen4RMSNorm(
            self.hc_hidden_size,
            group_size=hidden_size,
            eps=rms_norm_eps,
            dtype=dtype,
        )
        self.norm_query = Qwen4RMSNorm(
            self.hc_hidden_size,
            group_size=hidden_size,
            eps=rms_norm_eps,
            dtype=dtype,
        )
        self.norm_conv = Qwen4RMSNorm(
            self.hc_hidden_size,
            group_size=hidden_size,
            eps=rms_norm_eps,
            dtype=dtype,
        )
        self.conv1d_weight = Tensor.zeros(
            [self.hc_hidden_size, conv_kernel_size], dtype=dtype
        )

    def forward(
        self,
        hidden_states: Tensor,
        ngram_emb: Tensor,
        conv_history: Tensor,
    ) -> Tensor:
        t_dim = hidden_states.shape[0]
        dtype = hidden_states.dtype
        dev = hidden_states.device

        key_3d = (
            self.norm_key(self.key_proj(ngram_emb))
            .cast(DType.float32)
            .reshape((t_dim, self.hc_count, self.hidden_size))
        )
        value_3d = (
            self.value_proj(ngram_emb)
            .cast(DType.float32)
            .reshape((t_dim, 1, self.hidden_size))
        )
        query_3d = (
            self.norm_query(hidden_states)
            .cast(DType.float32)
            .reshape((t_dim, self.hc_count, self.hidden_size))
        )

        inv_sqrt_h = Tensor.full(
            [1],
            1.0 / math.sqrt(float(self.hidden_size)),
            dtype=DType.float32,
            device=dev,
        )
        raw_gate = F.sum(key_3d * query_3d, axis=-1) * inv_sqrt_h
        clamped = F.max(
            F.abs(raw_gate),
            Tensor.full([1], 1e-6, dtype=DType.float32, device=dev),
        )
        zero = Tensor.full([1], 0.0, dtype=DType.float32, device=dev)
        one = Tensor.full([1], 1.0, dtype=DType.float32, device=dev)
        neg_one = Tensor.full([1], -1.0, dtype=DType.float32, device=dev)
        sign_gate = F.where(
            raw_gate > zero, one, F.where(raw_gate < zero, neg_one, zero)
        )
        signed_sqrt = F.sqrt(clamped) * sign_gate

        gated_val = (
            (F.sigmoid(signed_sqrt) * value_3d)
            .reshape((t_dim, self.hc_hidden_size))
            .cast(dtype)
        )
        gated_normed = self.norm_conv(gated_val)

        # Decode-step depthwise causal conv1d: [kernel_size, hc_hidden_size]
        taps = F.concat([conv_history, gated_normed], axis=0)
        conv_raw = F.sum(
            taps.cast(DType.float32)
            * F.transpose(self.conv1d_weight, 0, 1).cast(DType.float32),
            axis=0,
        )
        return gated_val + F.silu(conv_raw).cast(dtype)
