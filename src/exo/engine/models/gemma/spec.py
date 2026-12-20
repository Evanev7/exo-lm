from exo.engine.models.spec import EosRule, FamilySpec

SPEC = FamilySpec(
    name="gemma",
    model_types=frozenset({"gemma4"}),
    eos_rules=(EosRule(("gemma-4", "gemma-3"), (1, 106, 50)),),
)
