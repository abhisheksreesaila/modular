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

"""Tests for Qwen4MoE ModuleV3 configuration, weight rules, and layer classes."""

from __future__ import annotations

import re

from max.nn import Module
from max.pipelines.lib import Ignore, WeightRenaming
from max_contrib.architectures.qwen4_moe import (
    QWEN4_MOE_WEIGHT_RULES,
    Qwen4MoeDecoderMLPStage,
    Qwen4MoeTextConfig,
)
from max_contrib.architectures.qwen4_moe.layers import (
    Qwen4MoeSparseBlock,
    Qwen4PLELayer,
    Qwen4QSAIndexer,
    Qwen4RMSNorm,
    Qwen4TextGatedResidual,
)


def test_qwen4_moe_text_config_defaults() -> None:
    """Default config matches Qwen4-35B-A3B / Swift-Qwen4-35B-A3B dimensions."""
    cfg = Qwen4MoeTextConfig()
    assert cfg.hidden_size == 2048
    assert cfg.num_hidden_layers == 40
    assert cfg.num_experts == 256
    assert cfg.num_experts_per_tok == 8
    assert cfg.hc_count == 4
    assert cfg.hc_lowrank == 256
    assert cfg.ple_layer_ids == [2]
    assert cfg.indexer_n_heads == 4
    assert cfg.indexer_kv_heads == 1


def test_qwen4_moe_weight_rules_strip_prefixes_and_ignore_mtp() -> None:
    """Weight rules ignore MTP weights and rewrite HF prefixes and PLE conv1d."""
    ignore_rules = [r for r in QWEN4_MOE_WEIGHT_RULES if isinstance(r, Ignore)]
    rename_rules = [
        r for r in QWEN4_MOE_WEIGHT_RULES if isinstance(r, WeightRenaming)
    ]

    assert any(
        re.search(r.pattern, "mtp.layers.0.weight") for r in ignore_rules
    )

    sample = "model.language_model.layers.2.ple.conv1d.weight"
    renamed = sample
    for rule in rename_rules:
        renamed = re.sub(rule.pattern, rule.replacement, renamed)
    assert renamed == "layers.2.ple.conv1d_weight"

    visual = "model.visual.blocks.0.attn.qkv.weight"
    for rule in rename_rules:
        visual = re.sub(rule.pattern, rule.replacement, visual)
    assert visual == "vision_encoder.blocks.0.attn.qkv.weight"


def test_qwen4_moe_layers_are_module_v3_subclasses() -> None:
    """All Qwen4MoE building blocks inherit from max.nn.Module."""
    for cls in (
        Qwen4RMSNorm,
        Qwen4TextGatedResidual,
        Qwen4PLELayer,
        Qwen4QSAIndexer,
        Qwen4MoeSparseBlock,
        Qwen4MoeDecoderMLPStage,
    ):
        assert issubclass(cls, Module)
