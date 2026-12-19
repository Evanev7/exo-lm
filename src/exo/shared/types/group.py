"""How the ranks of a model split across machines reach each other (exo.engine.ranks)."""

from exo.utils.pydantic_ext import FrozenModel


class RingGroup(FrozenModel):
    """MLX's ring backend: TCP between the ranks.

    hosts is each rank's `ip:port`, in rank order, as this rank reaches them. A rank listens
    on its own entry (`0.0.0.0:port`, say) and connects to its neighbours'."""

    hosts: list[str]

    @property
    def world_size(self) -> int:
        return len(self.hosts)


class JacclGroup(FrozenModel):
    """MLX's JACCL backend: RDMA over Thunderbolt between Macs.

    devices[i][j] is the RDMA interface on rank i that reaches rank j (`rdma_en7`, say), None
    on the diagonal; the same matrix on every rank. coordinator is the `ip:port` the ranks
    meet at to set the connections up: rank 0 listens on it, the others connect to it."""

    devices: list[list[str | None]]
    coordinator: str

    @property
    def world_size(self) -> int:
        return len(self.devices)


GroupConfig = RingGroup | JacclGroup
