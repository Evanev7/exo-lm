"""Meta's Muse models, which share a tokenizer and the ATEM chat format:

- Muse Spark Open (muse_spark): latent MoE on every layer (256 experts, top 8, run at a
  compressed width between two projections), sliding-window RoPE layers and full NoPE
  layers, gated attention and gated residuals.
- Muse Glimmer 1.0 and 1.5 (muse_glimmer): a dense 30B distilled from Muse Spark, three
  sliding-window RoPE layers to one full NoPE layer, gated attention, zero-centred
  sandwich norms and a softcapped LM head."""
