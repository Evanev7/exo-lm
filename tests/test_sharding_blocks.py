"""A wrapper put in a layer's place (exo.engine.sharding.blocks)."""

import mlx.core as mx
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from exo.engine.sharding.blocks import ShardedMoE, replace_layer


class _Doubler(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(2, 2)
        self.use_sliding = True

    def __call__(self, x: mx.array) -> mx.array:
        return x * 2


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = _Doubler()


def test_the_wrapper_takes_the_layers_place() -> None:
    block = _Block()
    original = block.mlp

    wrapper = replace_layer(block, "mlp", ShardedMoE(block.mlp))

    assert block.mlp is wrapper
    assert wrapper.original_layer is original


def test_without_a_group_the_wrapper_computes_what_the_layer_did() -> None:
    block = _Block()
    x = mx.array([[1.0, -3.0]])
    expected = block.mlp(x)

    replace_layer(block, "mlp", ShardedMoE(block.mlp))

    assert block.mlp(x).tolist() == expected.tolist()


def test_the_wrapper_passes_on_the_attributes_it_lacks() -> None:
    block = _Block()
    proj = block.mlp.proj

    wrapper = replace_layer(block, "mlp", ShardedMoE(block.mlp))

    assert wrapper.use_sliding is True
    assert wrapper.proj is proj


def test_the_wrapped_layers_weights_leave_the_blocks_parameters() -> None:
    """As the code is, not as it must be: a wrapper keeps its layer under a name that starts
    with an underscore, and MLX leaves such names out of parameters(). The weights are still
    held, and still found by walking the block as the dict it is."""
    block = _Block()
    assert [name for name, _ in tree_flatten(block.parameters())] == [
        "mlp.proj.weight",
        "mlp.proj.bias",
    ]

    replace_layer(block, "mlp", ShardedMoE(block.mlp))

    assert tree_flatten(block.parameters()) == []
    assert [name for name, _ in tree_flatten(block.children())] == [
        "mlp._original_layer.proj.weight",
        "mlp._original_layer.proj.bias",
    ]


def test_a_wrapper_of_another_layer_is_refused() -> None:
    block = _Block()

    with pytest.raises(AssertionError, match=r"does not wrap _Block\.mlp"):
        replace_layer(block, "mlp", ShardedMoE(_Doubler()))
