from collections.abc import Iterator

import pytest

from tests.server import ExoServer, model_under_test


@pytest.fixture(scope="session")
def server() -> Iterator[ExoServer]:
    """One exo-lm for every test that only asks it things: the model is loaded once."""
    with ExoServer(model_under_test()) as running:
        yield running
