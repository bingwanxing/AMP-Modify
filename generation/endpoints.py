"""Normalize OpenAI-compatible root URLs shared by generation and planning."""


def api_base_url(value: str | None) -> str:
    root = (value or "https://api.openai.com/v1").strip().rstrip("/")
    for endpoint in ("/chat/completions", "/responses"):
        if root.endswith(endpoint):
            return root[:-len(endpoint)]
    return root


def api_endpoint_url(value: str | None, endpoint: str) -> str:
    return f"{api_base_url(value)}/{endpoint.lstrip('/')}"
