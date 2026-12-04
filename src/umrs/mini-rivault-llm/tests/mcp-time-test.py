"""Live MCP example; endpoint and any credential are explicit operator inputs."""

import asyncio
import os
import sys

ENDPOINT = os.environ.get("UMRS_TEST_LLM_ENDPOINT", "")
if not ENDPOINT:
    print("set UMRS_TEST_LLM_ENDPOINT to the MCP endpoint to test", file=sys.stderr)
    raise SystemExit(2)

from fastmcp import (
    Client,
)

# No credential is stored here. Public/local endpoints need no header; a
# protected endpoint receives OPENAI_API_KEY solely from the caller environment.
_api_key = os.environ.get("OPENAI_API_KEY", "")
config = {
    "mcpServers": {
        "time": {
            "url": ENDPOINT,
            "headers": {"x-litellm-api-key": f"Bearer {_api_key}"} if _api_key else {},
        }
    }
}
client = Client(config)


async def main():
    async with client:
        tools = await client.list_tools()
        print(f"Available tools: {[tool.name for tool in tools]}")
        response = await client.call_tool(name="current_time")
        print(f"Response:\n{response}\n")


if __name__ == "__main__":
    asyncio.run(main())
