"""Mistral Large 4 (mistral_large4, text only): MLA without query LoRA, NoPE layers, YaRN
RoPE with learned frequency scales, per-head log-position query scaling, DSA indexers that
some layers share, latent KV caches that some layers share, and a mixture of experts (128
routed, top 4, softmax router, plus a shared expert)."""
