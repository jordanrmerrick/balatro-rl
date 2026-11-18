import pytest

from balatro.engine import new_run
from balatro.registry import load_all_content

load_all_content()


@pytest.fixture
def run():
    """A fresh run in a round-less state, for scoring tests."""
    return new_run(seed=1)
