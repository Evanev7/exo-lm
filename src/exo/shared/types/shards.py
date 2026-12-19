from typing import TypeAlias, final

from pydantic import Field

from exo.shared.types.model import ModelCard
from exo.utils.pydantic_ext import FrozenModel


class BaseShardMetadata(FrozenModel):
    """The part of the model one rank runs."""

    model_card: ModelCard
    device_rank: int
    world_size: int

    start_layer: int = Field(ge=0)
    end_layer: int = Field(ge=0)
    n_layers: int = Field(ge=0)

    @property
    def is_first_layer(self) -> bool:
        return self.start_layer == 0

    @property
    def is_last_layer(self) -> bool:
        return self.end_layer == self.n_layers


@final
class PipelineShardMetadata(BaseShardMetadata):
    """Pipeline parallelism: this rank runs the layers [start_layer, end_layer), and the ranks
    run one after the other."""


@final
class TensorShardMetadata(BaseShardMetadata):
    """Tensor parallelism: every rank runs every layer, each a share of it."""


ShardMetadata: TypeAlias = PipelineShardMetadata | TensorShardMetadata
