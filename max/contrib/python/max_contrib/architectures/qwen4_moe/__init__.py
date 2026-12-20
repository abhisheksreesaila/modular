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
"""Qwen4MoE ModuleV3 layers and decoder blocks."""

from .model_config import Qwen4MoeTextConfig
from .qwen4_moe import Qwen4MoeDecoderMLPStage
from .weight_adapters import QWEN4_MOE_WEIGHT_RULES

__all__ = [
    "QWEN4_MOE_WEIGHT_RULES",
    "Qwen4MoeDecoderMLPStage",
    "Qwen4MoeTextConfig",
]
