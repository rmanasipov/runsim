import pytest


@pytest.fixture
def anyio_backend():
    """fastmcp's API is async; asyncio alone is enough for these tests."""
    return "asyncio"
