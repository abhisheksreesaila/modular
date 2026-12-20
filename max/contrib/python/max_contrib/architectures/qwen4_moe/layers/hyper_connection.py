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
"""Qwen4 4-stream Hyper-Connections (``Qwen4MoeTextGatedResidual``) on ModuleV3."""

from __future__ import annotations

from max import functional as F
from max.dtype import DType
from max.nn import Linear, Module
from max.tensor import Tensor

from .norm import Qwen4RMSNorm

__all__ = ["Qwen4TextGatedResidual"]


class Qwen4TextGatedResidual(Module[[Tensor], tuple[Tensor, Tensor, Tensor]]):
    """Multi-stream gated residual mixer matching ``Qwen4MoeTextGatedResidual``.

    Weight attribute names match the Hugging Face checkpoint layout directly:
    ``hc_norm``, ``input_mix_weight_down``, ``input_mix_weight_up``, and
    ``block_inject_weight``.
    """

    def __init__(
        self,
        *,
        hidden_size: int = 2048,
        hc_count: int = 4,
        hc_lowrank: int = 256,
        rms_norm_eps: float = 1e-6,
        dtype: DType = DType.bfloat16,
    ) -> None:
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        self.hc_hidden_size = hc_count * hidden_size

        self.hc_norm = Qwen4RMSNorm(
            self.hc_hidden_size,
            group_size=hidden_size,
            eps=rms_norm_eps,
            dtype=dtype,
        )
        self.input_mix_weight_down = Linear(
            self.hc_hidden_size, hc_lowrank, bias=False
        )
        self.input_mix_weight_up = Linear(
            hc_lowrank, self.hc_hidden_size, bias=False
        )
        self.block_inject_weight = Linear(
            self.hc_hidden_size, hc_count, bias=False
        )

    def forward(self, hyper_input: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Returns ``(mixed_input, hyper_input, injection_weights)``."""
        t_dim = hyper_input.shape[0]
        inv_hc = Tensor.full(
            [1],
            1.0 / float(self.hc_count),
            dtype=hyper_input.dtype,
            device=hyper_input.device,
        )
        two = Tensor.full(
            [1], 2.0, dtype=hyper_input.dtype, device=hyper_input.device
        )

        normed = self.hc_norm(hyper_input)
        mix = F.silu(self.input_mix_weight_down(normed) * inv_hc)
        mix = F.sigmoid(self.input_mix_weight_up(mix))
        mix_3d = mix.reshape((t_dim, self.hc_count, self.hidden_size))
        normed_3d = normed.reshape((t_dim, self.hc_count, self.hidden_size))
        mixed_input = F.squeeze(F.mean(mix_3d * normed_3d, axis=1), axis=1)

        injection_weights = two * F.sigmoid(
            self.block_inject_weight(normed) * inv_hc
        )
        return mixed_input, hyper_input, injection_weights

    def combine(
        self,
        hyper_input: Tensor,
        block_out: Tensor,
        injection_weights: Tensor,
    ) -> Tensor:
        """Injects ``block_out`` back into all ``hc_count`` residual streams."""
        t_dim = hyper_input.shape[0]
        injected = (
            block_out.reshape((t_dim, 1, self.hidden_size))
            * injection_weights.reshape((t_dim, self.hc_count, 1))
        ).reshape((t_dim, self.hc_hidden_size))
        return hyper_input + injected
