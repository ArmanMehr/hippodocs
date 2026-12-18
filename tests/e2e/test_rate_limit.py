from __future__ import annotations

import os

from fastapi.testclient import TestClient

os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
os.environ["LANGFUSE_PUBLIC_KEY"] = ""
os.environ["LANGFUSE_SECRET_KEY"] = ""
os.environ["LANGFUSE_HOST"] = ""
os.environ["LANGFUSE_BASE_URL"] = ""


def test_rate_limit_exceeded_returns_custom_rate_limit_error(
    client: TestClient,
) -> None:
    responses = [
        client.post(
            "/v1/workspaces/999/ask/",
            json={"question": "test"},
        )
        for _ in range(35)
    ]
    rate_limited_response = responses[-1]
    assert rate_limited_response.status_code == 429
    data = rate_limited_response.json()
    assert data["error_code"] == "rate_limit_exceeded"
    assert "timestamp" in data
