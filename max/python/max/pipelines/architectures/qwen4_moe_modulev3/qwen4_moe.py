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
"""Qwen4MoE hybrid decoder blocks on ModuleV3."""

from __future__ import annotations

from max.dtype import DType
from max.nn import Module
from max.tensor import Tensor

from .layers.hyper_connection import Qwen4TextGatedResidual
from .layers.moe import Qwen4MoeSparseBlock
from .model_config import Qwen4MoeTextConfig

__all__ = ["Qwen4MoeDecoderMLPStage"]


class Qwen4MoeDecoderMLPStage(Module[[Tensor], Tensor]):
    """Composed Qwen4 MLP stage: Hyper-Connection pre -> 256E MoE + Shared -> Hyper-Connection combine.

    Weight attribute names (``mlp_hyper_connection.*`` and ``mlp.*``) match
    Hugging Face ``Qwen4MoeForConditionalGeneration`` layers directly.
    """

    def __init__(
        self,
        config: Qwen4MoeTextConfig,
        *,
        dtype: DType = DType.bfloat16,
    ) -> None:
        self.mlp_hyper_connection = Qwen4TextGatedResidual(
            hidden_size=config.hidden_size,
            hc_count=config.hc_count,
            hc_lowrank=config.hc_lowrank,
            rms_norm_eps=config.rms_norm_eps,
            dtype=dtype,
        )
        self.mlp = Qwen4MoeSparseBlock(
            hidden_size=config.hidden_size,
            num_experts=config.num_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            moe_intermediate_size=config.moe_intermediate_size,
            shared_expert_intermediate_size=config.shared_expert_intermediate_size,
            norm_topk_prob=True,
            dtype=dtype,
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        mixed, hyper_in, inj = self.mlp_hyper_connection(hidden_states)
        moe_out = self.mlp(mixed)
        return self.mlp_hyper_connection.combine(hyper_in, moe_out, inj)
