# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Opt-in A3 worker extension for the cross-service cold-start experiment."""

from __future__ import annotations

import hashlib
import json
import os
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from afd_plugin.model_executor.models.npu.deepseek_v4 import AFDDeepseekV4DecoderLayer
from afd_plugin.v1.worker.npu.ffn_worker import AFDNPUFFNWorker

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from afd_plugin.v1.worker.npu.async_ffn_model_runner import AsyncNPUFFNModelRunner
    from afd_plugin.v1.worker.npu.attention_model_runner_v2 import (
        AFDNPUAttentionModelRunnerV2,
    )


def digest(tensor: torch.Tensor) -> str:
    data = tensor.detach().contiguous().cpu().view(torch.uint8).numpy()
    return hashlib.sha256(data).hexdigest()


class ColdStartEvidence:
    model_runner: AsyncNPUFFNModelRunner | AFDNPUAttentionModelRunnerV2
    vllm_config: VllmConfig
    observed_ffn_ranks: set[int]

    def afd_observe_routes(self):
        """Record the destination shards of real eager requests after startup."""
        connector = self.model_runner.connector
        send = connector.send_attn_output
        self.observed_ffn_ranks = set()

        @wraps(send)
        def record(hidden_states, context, **kwargs):
            ids = kwargs["topk_ids"]
            routed = ids[ids >= 0] // connector.expert_per_rank
            self.observed_ffn_ranks.update(routed.unique().cpu().tolist())
            return send(hidden_states, context, **kwargs)

        connector.send_attn_output = record

    def afd_cold_start_snapshot(self):
        """Save A evidence after requests; F evidence is saved before receiving."""
        if self.model_runner.connector.topology.role == "attention":
            return _write_snapshot(self)
        return str(_snapshot_path(self.model_runner.connector.world_rank))


def _snapshot_path(rank: int) -> Path:
    return Path(os.environ["AFD_COLD_START_RESULTS"]) / f"rank-{rank}.json"


def _write_snapshot(worker):
    runner = worker.model_runner
    topology = runner.connector.topology
    parallel = worker.vllm_config.parallel_config
    snapshot = {
        "role": topology.role,
        "native_dp": parallel.data_parallel_rank,
        "role_rank": topology.role_rank,
        "cam_rank": topology.world_rank,
    }
    if topology.role == "ffn":
        layers = {}
        for model in (runner.model, runner.draft_model):
            if model is None:
                continue
            weights, reason = model.get_quantized_expert_weights()
            assert weights, reason
            for layer in model.modules():
                if not isinstance(layer, AFDDeepseekV4DecoderLayer):
                    continue
                owner = layer.mlp.experts.routed_experts
                mapping = owner.expert_map_manager.expert_map
                start = topology.role_rank * topology.expert_per_rank
                expected = [-1] * runner.connector.num_routed_experts
                expected[start : start + topology.expert_per_rank] = range(
                    topology.expert_per_rank
                )
                actual = (
                    mapping.tolist()
                    if mapping is not None
                    else list(range(len(expected)))
                )
                assert actual == expected, (layer.layer_idx, actual)
            for weight in weights:
                assert weight.layer_idx not in layers
                # Fingerprint both boundary slots of every finalized tensor.
                layers[weight.layer_idx] = {
                    name: [digest(tensor[0]), digest(tensor[-1])]
                    for name in (
                        "w13",
                        "w2",
                        "w13_scale",
                        "w2_scale",
                        "w13_bias",
                        "w2_bias",
                    )
                    if (tensor := getattr(weight, name)) is not None
                }
        snapshot["layers"] = layers
    else:
        params = {
            name: digest(param)
            for name, param in runner.model.named_parameters()
            if name.endswith(("attn_sink", "mlp.gate.weight"))
            or ".shared_experts." in name
        }
        assert params and any(name.endswith("attn_sink") for name in params)
        gates = [
            p
            for n, p in runner.model.named_parameters()
            if n.endswith("mlp.gate.weight")
        ]
        assert gates and all(
            p.shape[0] == runner.connector.num_routed_experts for p in gates
        )
        snapshot["weights"] = params
        snapshot["routed_to"] = sorted(worker.observed_ffn_ranks)

    # The DP frontend only returns the first engine's RPC response.
    path = _snapshot_path(topology.world_rank)
    path.write_text(json.dumps(snapshot, sort_keys=True))
    return str(path)


def _observe_ffn_load():
    load = AFDNPUFFNWorker.load_model

    @wraps(load)
    def load_and_snapshot(worker, *args, **kwargs):
        result = load(worker, *args, **kwargs)
        # An idle receive can block the stream. Copy fingerprints while the
        # worker owns finalized parameters and before it starts receiving.
        _write_snapshot(worker)
        return result

    AFDNPUFFNWorker.load_model = load_and_snapshot


_observe_ffn_load()
