# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""AFD configuration parsed from vLLM ``additional_config``."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, Literal
from uuid import UUID

from afd_plugin.config_utils import coerce_extra_bool as _coerce_bool
from afd_plugin.config_utils import coerce_extra_int as _coerce_int
from afd_plugin.config_utils import coerce_extra_positive_int as _coerce_positive_int

if TYPE_CHECKING:
    from vllm.config import VllmConfig

AFD_ADDITIONAL_CONFIG_KEY: Final[str] = "afd"
AFD_ASYNC_CONNECTOR: Final[str] = "CAMAsyncAFDConnector"
MEGA_CONNECTOR: Final[str] = "CAMAsyncMegaAFDConnector"
CAMP2P_CONNECTOR: Final[str] = "CAMP2pAFDConnector"
DEEPEP_M2N_CONNECTOR: Final[str] = "DeepEPM2NAFDConnector"
DEEPEP_M2N_CONNECTORS: Final[tuple[str, ...]] = (DEEPEP_M2N_CONNECTOR,)
AFDRole = Literal["attention", "ffn"]

SUPPORTED_AFD_ROLES: Final[tuple[str, ...]] = ("attention", "ffn")
SUPPORTED_AFD_CONNECTORS: Final[tuple[str, ...]] = (
    "P2pNcclAFDConnector",
    DEEPEP_M2N_CONNECTOR,
    CAMP2P_CONNECTOR,
    MEGA_CONNECTOR,
    AFD_ASYNC_CONNECTOR,
)

_ALIASES: Final[dict[str, str]] = {
    "afd_connector": "connector",
    "afd_role": "role",
    "afd_port": "port",
    "afd_host": "host",
    "async": "async_dp",
}


@dataclass(frozen=True)
class AFDConfig:
    """Plugin-owned AFD configuration.

    The plugin uses shorter keys inside ``additional_config["afd"]`` while
    preserving read-only compatibility aliases for legacy ``afd_*`` field
    names. Per-process role ranks are runtime state resolved from vLLM's
    parallel placement and are intentionally not stored in this configuration.
    """

    # Connector implementation name used to create the backend data path.
    connector: str = "P2pNcclAFDConnector"
    # Whether AFD owns async data-parallel runtime patches for this process.
    async_dp: bool = False
    # Role owned by this process: Attention sends hidden states; FFN receives.
    role: AFDRole = "attention"
    # Port used by the AFD connector rendezvous/control path.
    port: int = 1239
    # Host used by the AFD connector rendezvous/control path.
    host: str = "127.0.0.1"
    # Number of AFD Attention ranks participating in this topology.
    num_attention_ranks: int = 1
    # Number of AFD FFN ranks participating in this topology.
    num_ffn_ranks: int = 1
    # Whether Attention computes MoE gate outputs before sending to FFN.
    compute_gate_on_attention: bool = False
    # Timeout, in seconds, for the AFD world process group rendezvous.
    # The right value depends on rank count, placement, and model size, so
    # it is left to the caller (deployment tooling) rather than derived here.
    afd_process_group_timeout_s: int = 120
    connector_extra_config: dict[str, Any] = field(
        default_factory=dict, repr=False, hash=False
    )

    # Service-local numbering is opt-in, including at offset zero.
    dp_rank_offset: int | None = None
    ep_rank_offset: int | None = None

    # Frontend control metadata. Neither value changes the captured model graph.
    change_id: str | None = None
    control_timeout_s: int = 30

    def __post_init__(self) -> None:
        # Both direct construction and mapping input use one canonical wire ID.
        if self.change_id is not None:
            if not isinstance(self.change_id, str):
                raise ValueError("change_id must be a UUID string")
            try:
                object.__setattr__(self, "change_id", str(UUID(self.change_id)))
            except ValueError as exc:
                raise ValueError("change_id must be a UUID string") from exc

    @property
    def role_rank_offset(self) -> int | None:
        return self.dp_rank_offset if self.is_attention_server else self.ep_rank_offset

    @property
    def afd_connector(self) -> str:
        return self.connector

    @property
    def afd_role(self) -> AFDRole:
        return self.role

    @property
    def afd_port(self) -> int:
        return self.port

    @property
    def afd_host(self) -> str:
        return self.host

    @property
    def is_attention_server(self) -> bool:
        return self.role == "attention"

    @property
    def is_ffn_server(self) -> bool:
        return self.role == "ffn"

    def compute_hash(self) -> str:
        """Return a stable hash for graph-affecting AFD settings."""

        factors: list[str | bool | int] = [
            self.connector,
            self.async_dp,
            self.role,
            self.num_attention_ranks,
            self.num_ffn_ranks,
        ]
        if self.role_rank_offset is not None:
            factors.append(self.role_rank_offset)
        extra = (
            json.dumps(self.connector_extra_config, sort_keys=True)
            if self.connector_extra_config
            else ""
        )
        return hashlib.sha256((str(factors) + extra).encode()).hexdigest()

    def validate(self, *, expected_role: str | None = None) -> None:
        validate_afd_config(self, expected_role=expected_role)


def _normalize_mapping(
    raw: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    normalized: dict[str, Any] = {}
    connector_extra_config: dict[str, Any] | None = None
    valid_fields = set(AFDConfig.__dataclass_fields__)  # type: ignore[attr-defined]

    for key, value in raw.items():
        normalized_key = _ALIASES.get(key, key)
        if normalized_key == "connector_extra_config":
            if not isinstance(value, Mapping):
                raise TypeError(f"{key} must be a mapping")
            connector_extra_config = dict(value)
            continue
        if normalized_key not in valid_fields:
            raise ValueError(
                "unknown AFD config field "
                f"{key!r}; put connector-specific values under "
                "'connector_extra_config'",
            )
        if normalized_key in normalized:
            raise ValueError(
                f"duplicate AFD config field for {normalized_key!r}: "
                f"both alias and canonical key were provided",
            )
        normalized[normalized_key] = value

    if "async_dp" in normalized:
        normalized["async_dp"] = _coerce_bool(
            normalized["async_dp"],
            field_name="async",
        )

    for field_name in (
        "port",
        "num_attention_ranks",
        "num_ffn_ranks",
    ):
        if field_name in normalized:
            normalized[field_name] = _coerce_int(
                normalized[field_name],
                field_name=field_name,
            )

    for key in ("dp_rank_offset", "ep_rank_offset"):
        if key in normalized and normalized[key] is None:
            raise ValueError(f"{key} must be a nonnegative integer")

    for key in ("afd_process_group_timeout_s", "control_timeout_s"):
        if key in normalized:
            normalized[key] = _coerce_positive_int(normalized[key], field_name=key)

    if "compute_gate_on_attention" in normalized:
        normalized["compute_gate_on_attention"] = _coerce_bool(
            normalized["compute_gate_on_attention"],
            field_name="compute_gate_on_attention",
        )

    return normalized, connector_extra_config or {}


def afd_config_from_mapping(
    raw: Mapping[str, Any],
    *,
    validate: bool = True,
    expected_role: str | None = None,
) -> AFDConfig:
    if not isinstance(raw, Mapping):
        raise TypeError(
            f"AFD config must be a mapping, got {type(raw).__name__}",
        )
    normalized, connector_extra_config = _normalize_mapping(raw)
    config = AFDConfig(**normalized, connector_extra_config=connector_extra_config)

    if validate:
        config.validate(expected_role=expected_role)
    return config


def connector_extra_config_from_mapping(raw: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise TypeError(
            f"AFD config must be a mapping, got {type(raw).__name__}",
        )
    _normalized, connector_extra_config = _normalize_mapping(raw)
    return connector_extra_config


def _additional_config_from_source(source: Any) -> Mapping[str, Any] | None:
    if source is None:
        return None
    if isinstance(source, Mapping):
        additional_config = source
    else:
        additional_config = source.additional_config
    if additional_config is None:
        return None
    if not isinstance(additional_config, Mapping):
        raise TypeError(
            "additional_config must be a mapping when parsing AFD config, "
            f"got {type(additional_config).__name__}",
        )
    return additional_config


def _afd_raw_from_source(source: Any) -> Mapping[str, Any] | None:
    additional_config = _additional_config_from_source(source)
    if additional_config is None:
        return None
    if AFD_ADDITIONAL_CONFIG_KEY not in additional_config:
        return None
    afd_raw = additional_config[AFD_ADDITIONAL_CONFIG_KEY]
    if not isinstance(afd_raw, Mapping):
        raise TypeError(
            f"AFD config must be a mapping, got {type(afd_raw).__name__}",
        )
    return afd_raw


def has_afd_config(source: Any) -> bool:
    additional_config = _additional_config_from_source(source)
    return bool(
        additional_config is not None and AFD_ADDITIONAL_CONFIG_KEY in additional_config
    )


def parse_optional_afd_config(
    source: Any,
    *,
    validate: bool = True,
    expected_role: str | None = None,
) -> AFDConfig | None:
    """Parse ``additional_config["afd"]`` when present."""

    afd_raw = _afd_raw_from_source(source)
    if afd_raw is None:
        return None
    return afd_config_from_mapping(
        afd_raw,
        validate=validate,
        expected_role=expected_role,
    )


def parse_afd_config(
    source: Any,
    *,
    validate: bool = True,
    expected_role: str | None = None,
) -> AFDConfig:
    """Parse required active ``additional_config["afd"]``."""

    config = parse_optional_afd_config(
        source,
        validate=validate,
        expected_role=expected_role,
    )
    if config is None:
        raise ValueError(
            'AFD config requires additional_config["afd"]; omit it to disable AFD',
        )
    return config


def connector_extra_config_from_source(source: Any) -> dict[str, Any]:
    afd_raw = _afd_raw_from_source(source)
    if afd_raw is None:
        return {}
    return connector_extra_config_from_mapping(afd_raw)


def is_afd_active(source: Any) -> bool:
    """Return true only when a present AFD config passes common validation."""

    return parse_optional_afd_config(source, validate=True) is not None


def is_afd_async_dp(vllm_config: VllmConfig) -> bool:
    """Return whether ``vllm_config`` selects AFD's async connector mode.

    This is a lightweight selector for import-time async-DP patches, not a full
    activation validator. Use ``is_afd_active`` or ``parse_afd_config`` when
    common config validity is required.
    """

    config = parse_optional_afd_config(vllm_config, validate=False)
    return (
        config is not None
        and config.async_dp
        and config.connector in (AFD_ASYNC_CONNECTOR, MEGA_CONNECTOR)
    )


def validate_afd_config(
    config: AFDConfig,
    *,
    expected_role: str | None = None,
) -> None:
    """Validate AFD config values without importing vLLM or CUDA modules."""

    if config.role not in SUPPORTED_AFD_ROLES:
        raise ValueError(
            f"AFD role must be one of {SUPPORTED_AFD_ROLES!r}, got {config.role!r}",
        )
    if expected_role is not None and config.role != expected_role:
        raise ValueError(
            f"AFD role mismatch: expected {expected_role!r}, got {config.role!r}",
        )
    if config.connector not in SUPPORTED_AFD_CONNECTORS:
        raise ValueError(
            "AFD connector must be one of "
            f"{SUPPORTED_AFD_CONNECTORS!r}, got {config.connector!r}",
        )
    if config.async_dp and config.connector not in (
        AFD_ASYNC_CONNECTOR,
        MEGA_CONNECTOR,
    ):
        raise ValueError(
            "AFD async mode requires CAMAsyncAFDConnector or CAMAsyncMegaAFDConnector",
        )
    if config.connector == "P2pNcclAFDConnector":
        from afd_plugin.distributed import validate_p2p_topology

        validate_p2p_topology(config)
    if config.dp_rank_offset is not None or config.ep_rank_offset is not None:
        if config.connector != AFD_ASYNC_CONNECTOR:
            raise ValueError("AFD rank offsets require CAMAsyncAFDConnector")
        other_offset = (
            config.ep_rank_offset
            if config.is_attention_server
            else config.dp_rank_offset
        )
        if other_offset is not None:
            raise ValueError(
                "only dp_rank_offset on Attention or ep_rank_offset on FFN is valid"
            )
        offset = config.role_rank_offset
        if type(offset) is not int or offset < 0:
            raise ValueError("AFD rank offset must be a nonnegative integer")
    if not config.host:
        raise ValueError("AFD host must be non-empty")
    if not 0 < config.port < 65536:
        raise ValueError(f"AFD port must be in 1..65535, got {config.port}")
    if config.num_attention_ranks <= 0:
        raise ValueError(
            f"num_attention_ranks must be positive, got {config.num_attention_ranks}",
        )
    if config.num_ffn_ranks <= 0:
        raise ValueError(
            f"num_ffn_ranks must be positive, got {config.num_ffn_ranks}",
        )
    if type(config.control_timeout_s) is not int or config.control_timeout_s <= 0:
        raise ValueError("control_timeout_s must be a positive integer")
    if config.change_id is not None:
        validate_recovery_config(config)


def recovery_attention_features(config: VllmConfig) -> tuple[str, ...]:
    """Resolved Attention execution paths that must drain on the executor."""
    parallel = config.parallel_config
    features = []
    if parallel.enable_dbo or parallel.use_ubatching:
        features.append("dbo")
    if parallel.use_sequence_parallel_moe:
        features.append("sp")
    if config.scheduler_config.async_scheduling:
        features.append("async")
    if config.speculative_config is not None:
        features.append(
            "draft" if config.speculative_config.enforce_eager else "draft_graph"
        )
    return tuple(features)


def ordered_attention_finish(config: VllmConfig) -> bool:
    # DBO joins its receive-hook owners at the native step boundary. Sampling
    # can also still own a draft proposal or an outstanding output copy.
    return (
        config.parallel_config.tensor_parallel_size > 1
        or not config.model_config.enforce_eager
        or bool(recovery_attention_features(config))
    )


def validate_recovery_runtime(
    config: VllmConfig, afd: AFDConfig, *, graph_peer: bool = False
) -> None:
    """Shared startup restrictions for the frontend and EngineCore."""
    parallel = config.parallel_config
    extra = afd.connector_extra_config
    width = _coerce_positive_int(
        extra.get("attn_ranks_per_dp", 1), field_name="attn_ranks_per_dp"
    )
    attention = afd.is_attention_server
    graph = not config.model_config.enforce_eager
    dbo = parallel.enable_dbo or parallel.use_ubatching
    spec = config.speculative_config
    if (
        parallel._api_process_count != 1
        or parallel.tensor_parallel_size != (width if attention else 1)
        or parallel.data_parallel_size_local != parallel.data_parallel_size
        or (
            dbo
            and (
                not attention
                or graph
                or not parallel.enable_dbo
                or parallel.num_ubatches != 2
                or spec is not None
            )
        )
    ):
        raise ValueError(
            "AFD recovery requires a single frontend, local matching Attention TP "
            "and FFN TP1; DBO needs two Eager A microbatches without speculation"
        )
    graph_world = graph or graph_peer
    advanced = spec is not None or (
        attention and bool(recovery_attention_features(config))
    )
    if width == 1 and not graph_world and not advanced:
        return
    pull = _coerce_bool(extra.get("ffn_mega_moe", False), field_name="ffn_mega_moe")
    if afd.num_attention_ranks % width:
        raise ValueError("AFD recovery requires complete Attention TP domains")
    if pull:
        features = recovery_attention_features(config)
        backend = "mp" if attention and width > 1 else "uni"
        if (
            graph_world
            or parallel.distributed_executor_backend != backend
            or not (
                (width == 1 and features == ("draft",)) or (width == 2 and not features)
            )
        ):
            raise ValueError(
                "MegaPull recovery requires synchronous eager execution: "
                "Attention TP1 uni or plain TP2 mp, FFN TP1 uni"
            )
    if graph_world or advanced or pull:
        modes = {"FULL", "FULL_DECODE_ONLY"} if attention else {"FULL"}
        if (
            width not in (1, 2, 4)
            or (width == 4 and advanced)
            or (
                graph
                and (
                    config.compilation_config.cudagraph_mode.name not in modes
                    or config.compilation_config.mode != 0
                )
            )
            or config.model_config.hf_text_config.model_type != "deepseek_v4"
            or config.lora_config is not None
            or config.kv_transfer_config is not None
            or (
                spec is not None
                and (
                    spec.method != "dspark"
                    or (attention and not graph and not spec.enforce_eager)
                )
            )
            or parallel.enable_eplb
            or (attention and config.cache_config.enable_prefix_caching)
            or _coerce_positive_int(
                extra.get("dynamicQuant", 0), field_name="dynamicQuant"
            )
            != 1
        ):
            raise ValueError(
                "advanced, graph or multi-TP recovery requires DeepSeek-V4 "
                "TP1/TP2 or plain TP4, dynamicQuant=1, mode 0 FULL "
                "(A also FULL_DECODE_ONLY), "
                "no prefix caching, LoRA, non-DSpark speculation, EPLB or KV transfer"
            )
    if attention and (
        (width > 1 and parallel.distributed_executor_backend != "mp")
        or parallel.nnodes_within_dp != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or (
            parallel.use_sequence_parallel_moe
            and (
                width != 2
                or parallel.data_parallel_size <= 1
                or not parallel.enable_expert_parallel
                or parallel.all2all_backend != "allgather_reducescatter"
            )
        )
        or config.kv_transfer_config is not None
    ):
        raise ValueError(
            "multi-TP recovery requires local mp and no PP, CP or KV transfer; "
            "Attention SP requires TP2, local DP>1 and EP allgather_reducescatter"
        )


def validate_recovery_config(config: AFDConfig) -> None:
    """Require an independently numbered Async CAM service for control operations."""
    if (
        config.connector != AFD_ASYNC_CONNECTOR
        or not config.async_dp
        or config.role_rank_offset is None
    ):
        raise ValueError("AFD recovery requires Async CAM with a rank offset")


__all__ = [
    "AFDConfig",
    "AFD_ASYNC_CONNECTOR",
    "afd_config_from_mapping",
    "AFD_ADDITIONAL_CONFIG_KEY",
    "AFDRole",
    "CAMP2P_CONNECTOR",
    "SUPPORTED_AFD_CONNECTORS",
    "SUPPORTED_AFD_ROLES",
    "connector_extra_config_from_mapping",
    "connector_extra_config_from_source",
    "has_afd_config",
    "is_afd_async_dp",
    "is_afd_active",
    "parse_afd_config",
    "parse_optional_afd_config",
    "validate_afd_config",
]
