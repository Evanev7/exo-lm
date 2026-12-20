from exo.engine.models.spec import EosRule, FamilySpec

SPEC = FamilySpec(
    name="gpt_oss",
    model_types=frozenset({"gpt_oss"}),
    eos_rules=(EosRule(("gpt-oss",), (200002, 200012)),),
)
