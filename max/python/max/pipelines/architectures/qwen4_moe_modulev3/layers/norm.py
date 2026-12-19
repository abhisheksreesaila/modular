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
"""Qwen4 RMSNorm on ModuleV3, reusing ``max.nn.norm.rms_norm`` with grouped streams."""

from __future__ import annotations

from max.dtype import DType
from max.nn import Module
from max.nn.norm.rms_norm import rms_norm
from max.tensor import Tensor

__all__ = ["Qwen4RMSNorm"]


class Qwen4RMSNorm(Module[[Tensor], Tensor]):
    """RMS normalization with ``1.0 + weight`` scaling and optional grouped streams.

    Matches ``Qwen4MoeTextRMSNorm(hidden_size, group_size=..., eps=...)``:
    when ``group_size`` is set, each group of ``group_size`` channels is
    normalized independently before applying the full-width ``1.0 + weight``
    scale.
    """

    def __init__(
        self,
        dim: int,
        *,
        eps: float = 1e-6,
        dtype: DType = DType.bfloat16,
        group_size: int | None = None,
        weight_offset: float = 1.0,
    ) -> None:
        if group_size is not None and dim % group_size != 0:
            raise ValueError(
                f"dim ({dim}) must be divisible by group_size ({group_size})."
            )
        self.dim = dim
        self.group_size = group_size
        self.eps = eps
        self.weight_offset = weight_offset
        self.weight = Tensor.zeros([dim], dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        """Returns ``x`` normalized and scaled in ``x``'s dtype."""
        if self.group_size is None or self.group_size == self.dim:
            return rms_norm(
                x,
                self.weight.cast(x.dtype),
                self.eps,
                weight_offset=self.weight_offset,
                multiply_before_cast=False,
            )

        num_groups = self.dim // self.group_size
        orig_shape = x.shape
        x_grp = x.reshape((*orig_shape[:-1], num_groups, self.group_size))
        w_grp = self.weight.cast(x.dtype).reshape((num_groups, self.group_size))
        # Normalize each group with unit weight, then apply the per-channel (weight_offset + weight) scale.
        ones = Tensor.ones([self.group_size], dtype=x.dtype, device=x.device)
        normed = rms_norm(
            x_grp,
            ones,
            self.eps,
            weight_offset=0.0,
            multiply_before_cast=False,
        )
        scale = (
            Tensor.full([1], self.weight_offset, dtype=DType.float32, device=x.device)
            + w_grp.cast(DType.float32)
        )
        out = (normed.cast(DType.float32) * scale).cast(x.dtype)
        return out.reshape(orig_shape)
