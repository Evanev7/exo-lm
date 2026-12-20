from collections.abc import Iterator

import pytest

from tests.server import ExoServer, models_under_test


@pytest.fixture(scope="session", params=models_under_test())
def model(request: pytest.FixtureRequest) -> str:
    """Each model the server tests are run on, as the command line names it."""
    name: str = request.param
    return name


@pytest.fixture(scope="session")
def server(model: str) -> Iterator[ExoServer]:
    """One exo-lm for every test that only asks it things: the model is loaded once."""
    with ExoServer(model) as running:
        yield running
