from __future__ import annotations

import pytest
from halfdesk_testkit import FakeHalfdesk, build_server

from langchain_halfdesk import HalfdeskToolkit


@pytest.fixture
def halfdesk() -> FakeHalfdesk:
    return FakeHalfdesk()


@pytest.fixture
async def toolkit(halfdesk: FakeHalfdesk):
    async with HalfdeskToolkit(target=build_server(halfdesk)) as loaded:
        yield loaded
