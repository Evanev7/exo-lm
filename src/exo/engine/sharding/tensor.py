from abc import ABC, abstractmethod
from collections.abc import Callable, Generator
from inspect import signature

import mlx.core as mx
from mlx import nn

from exo.types.runner_response import ModelLoadingResponse


def patch_tensor_model[T](model: T) -> T:
    """Patch model's __call__ to ensure distributed ops sync during inference."""
    cls = model.__class__
    original_call = cls.__call__
    call_signature = signature(original_call)

    def patched_call(
        self: T,
        *args: object,
        **kwargs: object,
    ) -> mx.array:
        logits: mx.array = original_call(self, *args, **kwargs)
        cache = call_signature.bind_partial(self, *args, **kwargs).arguments.get(
            "cache", None
        )

        # Add dependency to last cache entry to ensure distributed ops are evaluated
        if cache is not None and len(cache) > 0:
            last = cache[-1]
            dep_cache = last[0] if hasattr(last, "caches") else last
            if hasattr(dep_cache, "keys"):
                dep_cache.keys = mx.depends(dep_cache.keys, logits)

        return logits

    cls.__call__ = patched_call  # type: ignore[method-assign]
    return model


class TensorParallelShardingStrategy(ABC):
    def __init__(
        self,
        group: mx.distributed.Group,
        all_to_sharded_linear: Callable[..., nn.Linear],
        sharded_to_all_linear: Callable[..., nn.Linear],
        all_to_sharded_linear_in_place: Callable[..., None],
        sharded_to_all_linear_in_place: Callable[..., None],
    ):
        self.all_to_sharded_linear = all_to_sharded_linear
        self.sharded_to_all_linear = sharded_to_all_linear
        self.all_to_sharded_linear_in_place = all_to_sharded_linear_in_place
        self.sharded_to_all_linear_in_place = sharded_to_all_linear_in_place
        self.group = group
        self.N = group.size()

    def require_divides(self, count: int, what: str) -> None:
        """Raise unless the node count divides ``count`` (e.g. a layer's KV heads)."""
        if count % self.N:
            raise ValueError(
                f"Tensor parallelism over {self.N} nodes needs {self.N} to divide the "
                f"{count} {what}"
            )

    @abstractmethod
    def shard_model(
        self,
        model: nn.Module,
    ) -> Generator[ModelLoadingResponse, None, nn.Module]: ...
