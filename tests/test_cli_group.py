"""--jaccl-devices and --ring-hosts, as exo.cli reads them into a group's config."""

import json

import pytest

from exo.cli import UsageError, build_group_config, parse_args, parse_jaccl_devices
from exo.types.group import JacclGroup, JacclLink, RingGroup

MESH_OF_4 = [
    [None, "a", "b", "c"],
    ["a", None, "c", "b"],
    ["b", "c", None, "a"],
    ["c", "b", "a", None],
]
RING_OF_4 = [
    [None, "a", None, "c"],
    ["a", None, "c", None],
    [None, "c", None, "a"],
    ["c", None, "a", None],
]
LINE_OF_4 = [
    [None, "a", None, None],
    ["a", None, "c", None],
    [None, "c", None, "a"],
    [None, None, "a", None],
]
TWO_CABLES: list[list[JacclLink]] = [[None, ["x", "y"]], [["x", "y"], None]]
UNEQUAL_CABLES = [[None, ["x", "y"]], ["x", None]]


@pytest.mark.parametrize(
    ("devices", "ring"),
    [
        ([[None, "x"], ["x", None]], False),
        ([[None, "x"], ["x", None]], True),  # a ring of two
        (TWO_CABLES, False),
        (MESH_OF_4, False),
        (MESH_OF_4, True),  # a mesh is also a ring
        (RING_OF_4, False),  # only a ring: MLX runs it as one without being asked
        (RING_OF_4, True),
        (UNEQUAL_CABLES, False),  # a mesh uses the fewest any pair has
    ],
)
def test_a_matrix_mlx_will_take_is_passed_through(
    devices: list[list[object]], ring: bool
) -> None:
    assert parse_jaccl_devices(json.dumps(devices), ring) == devices


@pytest.mark.parametrize(
    ("text", "ring", "message"),
    [
        (json.dumps(LINE_OF_4), False, "neither a mesh"),
        (json.dumps(UNEQUAL_CABLES), True, "--jaccl-ring needs"),
        ('[["x", "x"], ["x", null]]', False, "square matrix"),  # the diagonal
        ('[[null, "x"]]', False, "square matrix"),  # not square
        ("[[null]]", False, "square matrix"),  # one rank
        ("[[null, []], [[], null]]", False, "square matrix"),  # no interface
        ('[[null, ""], ["", null]]', False, "square matrix"),  # no name
        ("[[null, 3], [3, null]]", False, "square matrix"),  # not a name
        ('{"a": 1}', False, "square matrix"),
        ("[[null,", False, "not JSON"),
    ],
)
def test_a_matrix_mlx_would_refuse_is_a_usage_error(
    text: str, ring: bool, message: str
) -> None:
    with pytest.raises(UsageError, match=message):
        parse_jaccl_devices(text, ring)


def _group(*flags: str) -> JacclGroup | RingGroup | None:
    return build_group_config(parse_args(["a-model", *flags]))


def test_one_machine_has_no_group() -> None:
    assert _group() is None


def test_jaccl_flags_make_a_jaccl_group() -> None:
    group = _group(
        "--jaccl-devices", json.dumps(TWO_CABLES),
        "--jaccl-coordinator", "10.0.0.1:52600",
        "--jaccl-ring",
    )  # fmt: skip
    assert group == JacclGroup(
        devices=TWO_CABLES, coordinator="10.0.0.1:52600", ring=True
    )
    assert group.world_size == 2


def test_ring_flags_make_a_ring_group() -> None:
    group = _group(
        "--ring-hosts", "0.0.0.0:52700, 10.0.0.2:52700",
        "--ring-source-ip", "10.0.0.1",
    )  # fmt: skip
    assert group == RingGroup(
        hosts=["0.0.0.0:52700", "10.0.0.2:52700"], source_ip="10.0.0.1"
    )


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--jaccl-ring"], "--jaccl-ring needs --jaccl-devices"),
        (["--ring-source-ip", "10.0.0.1"], "--ring-source-ip needs --ring-hosts"),
        (["--jaccl-devices", json.dumps(TWO_CABLES)], "needs --jaccl-coordinator"),
        (["--ring-hosts", "0.0.0.0:1"], "two or more"),
        (
            ["--ring-hosts", "0.0.0.0:1,10.0.0.2:1", "--ring-source-ip", "en0"],
            "not an IPv4 address",
        ),
        (
            ["--ring-hosts", "a:1,b:1", "--jaccl-devices", json.dumps(TWO_CABLES)],
            "not both",
        ),
    ],
)
def test_flags_that_do_not_describe_a_group_are_a_usage_error(
    flags: list[str], message: str
) -> None:
    with pytest.raises(UsageError, match=message):
        _group(*flags)
