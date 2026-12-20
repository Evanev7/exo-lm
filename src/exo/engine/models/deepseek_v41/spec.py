from exo.engine.models.spec import FamilySpec

SPEC = FamilySpec(
    name="deepseek_v41",
    model_types=frozenset({"deepseek_v41"}),
    # With fast synch, a tensor-parallel prefill over RDMA can stop making progress on
    # prompts of over about 1k tokens (where the sparse top-k selection starts).
    fast_synch=False,
)
