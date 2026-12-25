"""Optional ngrok HTTPS tunnel integration (disabled by default; never hardcodes or prints secrets)."""
from __future__ import annotations

import os
from typing import Any


def _resolve_ngrok_token() -> str | None:
    val = os.environ.get("NGROK_AUTHTOKEN")
    if val and val.strip():
        return val.strip()
    try:
        from google.colab import userdata  # type: ignore
        sec = userdata.get("NGROK_AUTHTOKEN")
        if sec and sec.strip():
            return sec.strip()
    except Exception:
        pass
    return None


def start_ngrok_tunnel(port: int = 8000, *, enabled: bool = False) -> dict[str, Any]:
    """Start an optional HTTPS ngrok tunnel only when explicitly enabled by the user.

    Respects Google Colab terms: tunneling is disabled by default. For production or persistent
    remote API hosting, deploy `api/server.py` on a dedicated NVIDIA L4 VM/container.
    """
    if not enabled:
        return {
            "enabled": False,
            "local_endpoint": f"http://127.0.0.1:{port}",
            "swagger_url": f"http://127.0.0.1:{port}/docs",
            "note": "Tunneling disabled by default. Set enable_ngrok=True and configure NGROK_AUTHTOKEN in Colab Secrets if remote access is permitted.",
        }

    token = _resolve_ngrok_token()
    if not token:
        raise RuntimeError(
            "NGROK_AUTHTOKEN is not configured. Add NGROK_AUTHTOKEN to Google Colab Secrets "
            "or environment variables (never hardcode tokens in notebook cells)."
        )

    from pyngrok import conf, ngrok

    conf.get_default().auth_token = token
    tunnel = ngrok.connect(port, proto="http", bind_tls=True)
    public_url = tunnel.public_url.rstrip("/")
    return {
        "enabled": True,
        "public_endpoint": public_url,
        "swagger_url": f"{public_url}/docs",
        "openapi_url": f"{public_url}/openapi.json",
        "auth_header": "X-API-Key: <ASSET_API_KEY>",
        "curl_example": (
            f'curl -X POST "{public_url}/generate" '
            '-H "X-API-Key: $ASSET_API_KEY" '
            '-F "image=@sheru_bhai.png" '
            '-F "asset_name=sheru_bhai" '
            '-F "asset_type=character" '
            '-F "profile=balanced" '
            '-F "target_triangles=15000" '
            '-F "output_format=glb"'
        ),
        "python_example": (
            "from client.sdk import AssetGeneratorClient\n"
            f'cli = AssetGeneratorClient("{public_url}", api_key=os.environ["ASSET_API_KEY"])\n'
            'result = cli.generate("sheru_bhai.png", name="sheru_bhai", asset_type="character", profile="balanced", triangles=15000, fmt="glb")\n'
        ),
    }


def stop_ngrok_tunnels() -> None:
    try:
        from pyngrok import ngrok
        ngrok.kill()
    except Exception:
        pass
