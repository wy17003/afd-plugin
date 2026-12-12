# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""Wire format for a Motor-directed, same-slot replacement."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from afd_plugin.config import AFDConfig, AFDRole


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class StoreEndpoint(_Record):
    host: str = Field(min_length=1, pattern=r"^[^\s/]+$")
    port: StrictInt = Field(ge=1, le=65535)


class Member(_Record):
    instance_id: StrictInt = Field(ge=0)
    ranks: StrictInt = Field(gt=0)


class Assignment(_Record):
    role: AFDRole
    dp_rank_offset: StrictInt | None = Field(default=None, ge=0)
    ep_rank_offset: StrictInt | None = Field(default=None, ge=0)


class Membership(_Record):
    """Ordered service slots. Under TP1 each preceding rank adds one offset."""

    attention: tuple[Member, Member]
    ffn: tuple[Member, Member]

    def local_member(self, config: AFDConfig, local_size: int) -> Member:
        members = self.attention + self.ffn
        if len({m.instance_id for m in members}) != len(members):
            raise ValueError("repeated AFD instance ID")
        if (
            sum(m.ranks for m in self.attention) != config.num_attention_ranks
            or sum(m.ranks for m in self.ffn) != config.num_ffn_ranks
        ):
            raise ValueError("role rank totals do not match the service configuration")
        offset = 0
        for member in self.attention if config.is_attention_server else self.ffn:
            if offset == config.role_rank_offset and member.ranks == local_size:
                return member
            offset += member.ranks
        raise ValueError("no slot matches this service's rank interval")


class TargetTopology(Membership):
    change_id: UUID
    previous_change_id: UUID | None = None
    replacement: StrictInt = Field(ge=0)
    store_endpoint: StoreEndpoint
    afd: Assignment
