from exo.engine.patches.standard_yarn_rope import patch_yarn_rope

_applied = False


def apply_mlx_patches() -> None:
    global _applied  # noqa: PLW0603
    if _applied:
        return
    _applied = True
    patch_yarn_rope()
