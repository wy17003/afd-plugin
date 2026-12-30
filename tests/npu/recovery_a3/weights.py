# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Read only the active checkpoint metadata and safetensors headers."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from safetensors import safe_open

DRAFT_STAGES = 3
BLOCK_SIZE = 5
INDEX = "quant_model_weights.safetensors.index.json"
EXPERT = re.compile(
    r"(?:model\.)?(layers|mtp)\.(\d+)\.(?:ffn|mlp)\.experts\.(\d+)\."
    r"(w1|w2|w3|gate_proj|down_proj|up_proj)\.weight"
)


def check_draft(config: dict, names: set[str]) -> dict:
    layers = config.get("n_mtp_layers")
    if layers is None:
        layers = config.get("dspark_num_mtp_layers", DRAFT_STAGES)
    stages = sorted({int(k.split(".")[1]) for k in names if k.startswith("mtp.")})
    # The pinned DeepSeek-V4 constructor reads dspark_target_layer_ids directly.
    targets = config.get("dspark_target_layer_ids")
    if layers != DRAFT_STAGES or stages != list(range(DRAFT_STAGES)):
        raise ValueError(f"需要三层 DSpark，配置层数={layers}，实际 mtp 层={stages}")
    if config.get("dspark_block_size") != BLOCK_SIZE or not config.get(
        "dspark_markov_rank"
    ):
        raise ValueError("需要 dspark_block_size=5 和 dspark_markov_rank")
    if (
        not isinstance(targets, list)
        or not targets
        or any(
            type(i) is not int or not 0 <= i < config["num_hidden_layers"]
            for i in targets
        )
    ):
        raise ValueError(f"DSpark 目标层无效: {targets}")
    for part in (".main_proj.weight", ".markov_head.", ".confidence_head."):
        if not any(k.startswith("mtp.") and part in k for k in names):
            raise ValueError(f"缺少 DSpark 权重: {part}")
    return {"mtp_stages": stages, "target_layers": targets, "block_size": BLOCK_SIZE}


def check_quantization(root: Path) -> None:
    quant = json.loads((root / "quant_model_description.json").read_bytes())
    types = {v for k, v in quant.items() if ".experts." in k and k.endswith(".weight")}
    if types != {"W4A8_DYNAMIC"}:
        raise ValueError(f"需要 W4A8_DYNAMIC 路由专家，实际为 {types}")
    if str(quant.get("group_size", 0)) != "0":
        raise ValueError("需要 per-channel W4A8_DYNAMIC")


def check_checkpoint(root: Path) -> dict:
    config = json.loads((root / "config.json").read_bytes())
    if config.get("model_type") != "deepseek_v4" or config["num_hidden_layers"] <= 0:
        raise ValueError(f"需要 DeepSeek-V4，实际为 {config.get('model_type')}")
    check_quantization(root)
    index = json.loads((root / INDEX).read_bytes())["weight_map"]
    names = set(index)
    draft = check_draft(config, names)
    shards: dict[str, set[str]] = defaultdict(set)
    projections: dict[tuple[str, int, str], set[int]] = defaultdict(set)
    for key, filename in index.items():
        shards[filename].add(key)
        if match := EXPERT.fullmatch(key):
            kind, layer, expert, proj = match.groups()
            projections[kind, int(layer), proj].add(int(expert))
    experts = set(range(config["n_routed_experts"]))
    for kind, count in (
        ("layers", config["num_hidden_layers"]),
        ("mtp", DRAFT_STAGES),
    ):
        for layer in range(count):
            for short, long in (
                ("w1", "gate_proj"),
                ("w2", "down_proj"),
                ("w3", "up_proj"),
            ):
                found = projections[kind, layer, short] | projections[kind, layer, long]
                if not experts or found != experts:
                    raise ValueError(
                        f"{kind}.{layer} {short} 专家数: {len(found)}/{len(experts)}"
                    )

    actual = {p.name for p in root.glob("*.safetensors")}
    if not shards or actual != shards.keys():
        raise ValueError(
            f"分片缺失={shards.keys() - actual} 多余={actual - shards.keys()}"
        )
    fingerprint = hashlib.sha256()
    for name in (
        "config.json",
        "quant_model_description.json",
        INDEX,
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        path = root / name
        if name == "tokenizer_config.json" and not path.exists():
            print("无 tokenizer_config.json，按 tokenizer.json 验证，不读取备份")
            continue
        fingerprint.update(path.read_bytes())
    total = 0
    for filename, expected in sorted(shards.items()):
        path = root / filename
        stat = path.stat()
        total += stat.st_size
        fingerprint.update(f"{filename}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        try:
            with safe_open(path, framework="numpy") as handle:
                if set(handle.keys()) != expected:
                    raise ValueError("张量名称与索引不一致")
        except Exception as exc:
            raise ValueError(f"分片检查失败 {filename}: {exc}") from exc
    return {
        "family": "dspark",
        "precision": "W4A8",
        "shards": len(shards),
        "bytes": total,
        "tensors": len(names),
        "layers": config["num_hidden_layers"],
        "experts": len(experts),
        "metadata_sha256": fingerprint.hexdigest(),
        **draft,
    }
