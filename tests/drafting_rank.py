"""One rank of a model with a drafter, in a process of its own (tests/test_drafters.py): what the
drafter is given of a pass of the model, and what it drafts from that.

    python -m tests.drafting_rank RANK HOSTS SHARDING MODEL DRAFTER OUTPUT

HOSTS are the ranks' addresses on this machine, with commas between. Writes OUTPUT, an .npz of
`hidden` ([tokens, layers, hidden]), of all but the last of TOKENS, and of `drafts`, after it.
"""

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

from exo.engine.caches.prefix import make_kv_cache
from exo.engine.drafters.drafter import DraftPrompt
from exo.engine.drafters.registry import load_drafter
from exo.engine.models.registry import architecture_for_model
from exo.engine.ranks import connect
from exo.engine.utils_mlx import load_mlx_items
from exo.types.common import ModelId
from exo.types.group import RingGroup
from exo.types.model import ModelSpec, layer_count, read_config, weights_size

TOKENS = [(7 * at + 3) % 90 for at in range(31)]


def main(
    rank: int, hosts: list[str], sharding: str, model_path: Path, drafter: Path
) -> dict[str, np.ndarray]:
    ranks = len(hosts)
    group = None
    if ranks > 1:
        group = connect(rank, RingGroup(hosts=hosts))
    layers = layer_count(read_config(model_path))
    pipeline = sharding == "pipeline"
    spec = ModelSpec(
        model_id=ModelId("tiny"),
        model_path=model_path,
        n_layers=layers,
        storage_size=weights_size(model_path),
        device_rank=rank,
        world_size=ranks,
        sharding="pipeline" if pipeline else "tensor",
        start_layer=rank * layers // ranks if pipeline else 0,
        end_layer=(rank + 1) * layers // ranks if pipeline else layers,
    )
    loading = load_mlx_items(spec, group)
    while True:
        try:
            next(loading)
        except StopIteration as loaded:
            model, _ = loaded.value
            break
    drafting, hidden_states = load_drafter(
        drafter,
        model,
        architecture_for_model(model),
        group=group,
        layer_count=layers,
        first_layer=spec.start_layer,
    )
    assert hidden_states is not None
    mx.eval(model(mx.array([TOKENS[:-1]]), cache=make_kv_cache(model)))
    hidden = hidden_states.last()[0]
    mx.eval(hidden)
    batch = drafting.batch()
    batch.add(DraftPrompt(0, TOKENS[:-1], hidden))
    drafts = batch.draft(TOKENS[-1:], drafting.draft_tokens)
    return {
        "hidden": np.array(hidden.astype(mx.float32)),
        "drafts": np.array(drafts[0]),
    }


if __name__ == "__main__":
    _, own_rank, addresses, how, model_directory, drafter_directory, output = sys.argv
    np.savez(
        output,
        allow_pickle=False,
        **main(
            int(own_rank),
            addresses.split(","),
            how,
            Path(model_directory),
            Path(drafter_directory),
        ),
    )
