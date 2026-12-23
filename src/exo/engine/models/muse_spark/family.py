from typing import Any

from mlx_lm.models.muse_spark import Model as MuseSparkModel

from exo.engine.models.family import (
    Architecture,
    EosRule,
    ModelClasses,
    ModelFamily,
    OutputParser,
)
from exo.engine.models.muse_spark.glimmer import Model as MuseGlimmerModel
from exo.engine.models.muse_spark.glimmer import ModelArgs as MuseGlimmerModelArgs
from exo.engine.models.muse_spark.parser import parse_muse_spark
from exo.engine.models.muse_spark.reasoning import (
    HOOK as REASONING_EFFORT_HOOK,
)
from exo.engine.models.muse_spark.reasoning import (
    KWARGS_HOOK as TEMPLATE_KWARGS_HOOK,
)
from exo.engine.models.muse_spark.sharding import (
    MuseGlimmerShardingStrategy,
    MuseSparkShardingStrategy,
    pipeline_parallel,
)
from exo.engine.models.taps import (
    DEFAULT_TAPS,
    EMBEDDING,
    HEAD,
    LAYERS,
    TapRefusedError,
    Taps,
    head_or_tied,
)


def _spark_head(model: Any) -> Any:
    """Its head, but for a model split by tensor: each rank then has the head's rows for a
    part of the vocabulary, which the model gathers after them, and a drafter reads its
    logits on one rank alone."""
    if model.sharding_group is not None:
        raise TapRefusedError(
            "Muse Spark's head is split across the ranks by --sharding tensor, and a drafter "
            "needs it whole: draft for it on one rank, or with --sharding pipeline"
        )
    return head_or_tied(model, model.model.language_model.embed_tokens)


# What a drafter may read of the loaded model (exo.engine.models.taps)
_SPARK_TAPS: Taps = {
    EMBEDDING: lambda m: m.model.language_model.embed_tokens,
    HEAD: _spark_head,
    LAYERS: lambda m: m.model.language_model.layers,
}

# Messages with recipients (reasoning to=self, answers to=user) and ATEM XML tool calls,
# whose values are text: typed against the request's schemas. Muse Spark's and both Muse
# Glimmers' chat templates write the same format, with the same special tokens at the same
# ids.
_OUTPUT_PARSER = OutputParser(
    parse=parse_muse_spark,
    after_thinking_parser=False,
    coerces_to_tool_schemas=True,
)

# Muse Spark (Meta's large latent-MoE model) and Muse Glimmer (a dense 30B distilled from
# it, 1.0 and 1.5) share a tokenizer, EOS tokens and the ATEM chat format; they differ in
# their model classes and sharding.
FAMILY = ModelFamily(
    name="muse_spark",
    model_types=frozenset({"muse_spark", "muse_glimmer"}),
    eos_rules=(
        # 200001 <|end_of_text|>, 200008 <|eot|>: generation_config.json's eos_token_id,
        # in Muse Spark and in Muse Glimmer 1.0 and 1.5. The tokenizer config names only
        # <|end_of_text|>, and a turn ends with <|eot|> (<|eom|> ends a message within the
        # turn: reasoning, a preamble, one tool call).
        EosRule((200001, 200008)),
    ),
    architectures=(
        # mlx-lm's muse_spark is the text model, with the checkpoint's vision tower (exo
        # serves the model as text only); the audio tower isn't loaded.
        Architecture(
            model_type="muse_spark",
            taps=_SPARK_TAPS,
            model_class=MuseSparkModel,
            tensor_parallel=MuseSparkShardingStrategy,
            pipeline_parallel=pipeline_parallel,
            # A window shorter than a prompt, and a layer without RoPE. Split in two by
            # pipeline, one half has no sliding-window layer and the other no
            # full-attention layer. No vision tower. Threshold: the window of 8 keys.
            tiny_config={
                "text_config": {
                    "layer_types": [
                        "full_attention",
                        "full_attention",
                        "sliding_attention",
                        "sliding_attention",
                    ],
                    "layer_rope_theta": [10000.0, 0.0, 10000.0, 10000.0],
                    "rope_parameters": {"rope_theta": 10000.0},
                    "hidden_size": 32,
                    "num_hidden_layers": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "sliding_window": 8,
                    "num_local_experts": 8,
                    "num_experts_per_tok": 2,
                    "moe_hidden_size": 16,
                    "moe_intermediate_size": 32,
                    "rms_norm_eps": 1e-6,
                    "post_norm_eps": 1e-6,
                    "final_logit_softcapping": 30.0,
                    "output_multiplier": 1.0,
                },
                # Not loaded; transformers, asked for the tokenizer, checks that the audio
                # tower's output is as wide as the text model
                "audio_config": {"out_hidden_size": 32},
            },
            output_parser=_OUTPUT_PARSER,
        ),
        # The text model of mlx-lm's muse_glimmer (glimmer.py: its sanitize also drops
        # the vision tower of Meta's own checkpoints, and its caches follow a pipeline
        # stage's layers). Pipeline parallelism is the generic split: one hidden state
        # between stages, and every layer norms its own input.
        Architecture(
            model_type="muse_glimmer",
            taps=DEFAULT_TAPS,
            model_class=MuseGlimmerModel,
            tensor_parallel=MuseGlimmerShardingStrategy,
            # The checkpoints' pattern of three sliding-window layers with RoPE and a
            # full-attention layer without, and a window shorter than a prompt. Split in
            # two by pipeline, the second half's layers are a sliding and a full one, where
            # the whole model's first two are both sliding: the caches must follow the
            # stage's own layers. Threshold: the window of 8 keys from the 9th token on.
            tiny_config={
                "text_config": {
                    "layer_types": [
                        "sliding_attention",
                        "sliding_attention",
                        "sliding_attention",
                        "full_attention",
                    ],
                    "layer_rope_theta": [10000.0, 10000.0, 10000.0, 0],
                    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
                    "hidden_size": 32,
                    "num_hidden_layers": 4,
                    "intermediate_size": 64,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "sliding_window": 8,
                    "max_position_embeddings": 512,
                    "rms_norm_eps": 1e-5,
                    "post_norm_eps": 1e-8,
                    "qk_scale_factor": 3.87,
                    "final_logit_softcapping": 20.0,
                    "output_multiplier": 0.19611613513818404,
                    "tie_word_embeddings": False,
                },
            },
            output_parser=_OUTPUT_PARSER,
        ),
    ),
    model_classes=(
        ModelClasses(
            model_type="muse_glimmer",
            model_class=MuseGlimmerModel,
            model_args_class=MuseGlimmerModelArgs,
        ),
    ),
    reasoning_effort_hooks=(REASONING_EFFORT_HOOK,),
    template_kwargs_hooks=(TEMPLATE_KWARGS_HOOK,),
)
