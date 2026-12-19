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
"""Qwen4 256-expert top-8 Sparse MoE + gated shared expert on ModuleV3.

Uses Modular's shared ``moe_create_indices``, ``grouped_matmul_ragged``, and
``moe_finalize`` ops so both single-token decode (T=1) and long prefill
(T=128..4096) execute through the same fused grouped-GEMM MoE kernels without
transposing Qwen4's checkpoint layout ``[E, 2*I, H]`` / ``[E, H, I]``.
"""

from __future__ import annotations

from max import functional as F
from max.dtype import DType
from max.nn import Linear, Module
from max.nn.kernels import (
    grouped_matmul_ragged,
    moe_create_indices,
    moe_finalize,
)
from max.tensor import Tensor

__all__ = ["Qwen4MoeExperts", "Qwen4MoeMLP", "Qwen4MoeSparseBlock"]


class Qwen4MoeMLP(Module[[Tensor], Tensor]):
    """SwiGLU MLP used for Qwen4's shared expert."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        self.gate_proj = Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen4MoeExperts(Module[[Tensor, Tensor, Tensor], Tensor]):
    """Packed 3D routed expert weights matching ``Qwen4MoeTextExperts``.

    Stores ``gate_up_proj [E, 2*I, H]`` and ``down_proj [E, H, I]`` directly
    in checkpoint layout — matching ``grouped_matmul_ragged``'s expected
    ``[num_experts, out_features, in_features]`` layout with zero transposes.
    """

    def __init__(
        self,
        *,
        num_experts: int = 256,
        num_experts_per_tok: int = 8,
        hidden_size: int = 2048,
        intermediate_size: int = 512,
        dtype: DType = DType.bfloat16,
    ) -> None:
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_up_proj = Tensor.zeros(
            [num_experts, 2 * intermediate_size, hidden_size], dtype=dtype
        )
        self.down_proj = Tensor.zeros(
            [num_experts, hidden_size, intermediate_size], dtype=dtype
        )

    def forward(
        self,
        hidden_states: Tensor,
        top_k_index: Tensor,
        top_k_weights: Tensor,
    ) -> Tensor:
        router_idx = F.reshape(top_k_index.cast(DType.int32), [-1])
        (
            token_expert_order,
            expert_start_indices,
            restore_token_order,
            expert_ids,
            expert_usage_stats,
        ) = moe_create_indices(router_idx, self.num_experts)

        permutated_states = F.gather(
            hidden_states,
            F.cast(
                token_expert_order // self.num_experts_per_tok, DType.int32
            ),
            axis=0,
        )
        gate_up_out = grouped_matmul_ragged(
            permutated_states,
            self.gate_up_proj,
            expert_start_indices,
            expert_ids,
            expert_usage_stats,
        )
        gate, up = F.split(
            gate_up_out,
            [self.intermediate_size, self.intermediate_size],
            axis=-1,
        )
        down_out = grouped_matmul_ragged(
            F.silu(gate) * up,
            self.down_proj,
            expert_start_indices,
            expert_ids,
            expert_usage_stats,
        )
        return moe_finalize(
            down_out, restore_token_order, top_k_weights, hidden_states.dtype
        )


class Qwen4MoeSparseBlock(Module[[Tensor], Tensor]):
    """Full Qwen4 SparseMoE block matching ``Qwen4MoeTextSparseMoeBlock``.

    Weight attribute names match Hugging Face checkpoints directly:
    ``gate``, ``experts``, ``shared_expert``, and ``shared_expert_gate``.
    """

    def __init__(
        self,
        *,
        hidden_size: int = 2048,
        num_experts: int = 256,
        num_experts_per_tok: int = 8,
        moe_intermediate_size: int = 512,
        shared_expert_intermediate_size: int = 512,
        norm_topk_prob: bool = True,
        dtype: DType = DType.bfloat16,
    ) -> None:
        self.top_k = num_experts_per_tok
        self.norm_topk_prob = norm_topk_prob
        self.gate = Linear(hidden_size, num_experts, bias=False)
        self.experts = Qwen4MoeExperts(
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            hidden_size=hidden_size,
            intermediate_size=moe_intermediate_size,
            dtype=dtype,
        )
        self.shared_expert = Qwen4MoeMLP(
            hidden_size, shared_expert_intermediate_size
        )
        self.shared_expert_gate = Linear(hidden_size, 1, bias=False)

    def forward(self, hidden_states: Tensor) -> Tensor:
        router_logits = self.gate(hidden_states)
        router_probs = F.softmax(router_logits.cast(DType.float32), axis=-1)
        top_vals, top_idx = F.top_k(router_probs, k=self.top_k, axis=-1)
        if self.norm_topk_prob:
            top_vals = top_vals / F.sum(top_vals, axis=-1)
        top_vals = top_vals.cast(hidden_states.dtype)

        routed_out = self.experts(hidden_states, top_idx, top_vals)
        shared_out = F.sigmoid(
            self.shared_expert_gate(hidden_states)
        ) * self.shared_expert(hidden_states)
        return routed_out + shared_out
