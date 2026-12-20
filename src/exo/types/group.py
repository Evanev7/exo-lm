"""How the ranks of a model split across machines reach each other (exo.engine.ranks)."""

from exo.types.base import FrozenModel


class RingGroup(FrozenModel):
    """MLX's ring backend: TCP between the ranks.

    hosts is each rank's `ip:port`, in rank order, as this rank reaches them. A rank listens
    on its own entry (`0.0.0.0:port`, say) and connects to its neighbours'.

    source_ip is the local address this rank's outgoing connection (to the next rank) leaves
    from, for a machine with several routes to it; None leaves the choice to the OS. It is
    this rank's own, unlike hosts."""

    hosts: list[str]
    source_ip: str | None = None

    @property
    def world_size(self) -> int:
        return len(self.hosts)


JacclLink = str | list[str] | None
"""The RDMA interfaces on one rank that reach another: one (`rdma_en7`), one per cable between
the two (`["rdma_en2", "rdma_en3"]`), or None where there is no cable."""


class JacclGroup(FrozenModel):
    """MLX's JACCL backend: RDMA over Thunderbolt between Macs.

    devices[i][j] is how rank i reaches rank j, None on the diagonal; the same matrix on every
    rank. Two topologies: a mesh, where every rank reaches every other, and a ring, where a
    rank reaches only rank i - 1 and rank i + 1. A matrix that is only a ring runs as one.
    One that is a mesh runs as a mesh unless ring is set, which is the only way to a ring
    of two or three ranks, where the two matrices are the same.

    coordinator is the `ip:port` the ranks meet at to set the connections up: rank 0 listens
    on it, the others connect to it."""

    devices: list[list[JacclLink]]
    coordinator: str
    ring: bool = False

    @property
    def world_size(self) -> int:
        return len(self.devices)


GroupConfig = RingGroup | JacclGroup
