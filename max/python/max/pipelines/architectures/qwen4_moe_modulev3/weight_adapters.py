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
"""Declarative weight rules for Qwen4MoE checkpoints on ModuleV3."""

from __future__ import annotations

from max.pipelines.lib import Ignore, WeightRenaming, WeightRule

__all__ = ["QWEN4_MOE_WEIGHT_RULES"]

QWEN4_MOE_WEIGHT_RULES: tuple[WeightRule, ...] = (
    Ignore(
        r"^mtp\.",
        reason="the multi-token prediction head, which only speculative-decoding"
        " pipelines load",
    ),
    WeightRenaming(r"^model\.visual\.", "vision_encoder."),
    WeightRenaming(r"^model\.language_model\.", ""),
    WeightRenaming(r"^model\.", ""),
    # PLE conv1d stores [hc_hidden_size, 1, kernel_size] -> module attribute conv1d_weight
    WeightRenaming(r"\.ple\.conv1d\.weight$", ".ple.conv1d_weight"),
)
