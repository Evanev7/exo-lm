from typing import TYPE_CHECKING, cast

import mlx.core as mx
from mlx import nn
from mlx.nn.layers.distributed import sum_gradients


class CustomMlxLayer(nn.Module):
    """Base class for replacing an MLX layer with a custom implementation."""

    def __init__(self, original_layer: nn.Module):
        super().__init__()
        dict.__setitem__(self, "_original_layer", original_layer)  # pyright: ignore[reportUnknownMemberType]

    @property
    def original_layer(self) -> nn.Module:
        return cast(nn.Module, self["_original_layer"])

    # Calls __getattr__ for any attributes not found on nn.Module (e.g. use_sliding)
    if not TYPE_CHECKING:

        def __getattr__(self, name):
            try:
                return super().__getattr__(name)
            except AttributeError:
                original_layer = cast(nn.Module, self["_original_layer"])
                return getattr(original_layer, name)


def replace_layer[W: CustomMlxLayer](parent: nn.Module, name: str, wrapper: W) -> W:
    """Put a wrapper where the layer it wraps is: `parent.<name> = wrapper`. Returns the wrapper.

    mlx-lm declares the attribute as the layer's own class, which the wrapper is not; it
    stands in for it, calling it and passing on every attribute it lacks itself. That one
    departure from the declared types is made here, for every family."""
    assert wrapper.original_layer is getattr(parent, name), (
        f"{type(wrapper).__name__} does not wrap {type(parent).__name__}.{name}"
    )
    setattr(parent, name, wrapper)
    return wrapper


class ShardedMoE(CustomMlxLayer):
    """Wraps any MoE layer with distributed sum_gradients / all_sum."""

    def __init__(self, layer: nn.Module):
        super().__init__(layer)
        self.sharding_group: mx.distributed.Group | None = None

    def __call__(self, x: mx.array) -> mx.array:
        if self.sharding_group is not None:
            x = sum_gradients(self.sharding_group)(x)
        y = self.original_layer.__call__(x)
        if self.sharding_group is not None:
            y = mx.distributed.all_sum(y, group=self.sharding_group)
        return y
