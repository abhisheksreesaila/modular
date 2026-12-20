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
"""Qwen4MoE ModuleV3 building-block layers."""

from .hyper_connection import Qwen4TextGatedResidual
from .moe import Qwen4MoeSparseBlock
from .norm import Qwen4RMSNorm
from .ple_ngram import Qwen4PLELayer
from .qsa_indexer import Qwen4QSAIndexer

__all__ = [
    "Qwen4MoeSparseBlock",
    "Qwen4PLELayer",
    "Qwen4QSAIndexer",
    "Qwen4RMSNorm",
    "Qwen4TextGatedResidual",
]
