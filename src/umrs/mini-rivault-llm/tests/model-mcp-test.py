"""Exercise tool calling against an explicitly selected test endpoint."""

import argparse
import os

from openai import OpenAI


def square_the_number(num: float) -> float:
    return num**2


tools = [
    {
        "type": "function",
        "function": {
            "name": "square_the_number",
            "description": "output the square of the number.",
            "parameters": {
                "type": "object",
                "required": ["input_num"],
                "properties": {
                    "input_num": {
                        "type": "number",
                        "description": "input_num is a number that will be squared",
                    }
                },
            },
        },
    }
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("UMRS_TEST_LLM_ENDPOINT"),
        help="OpenAI-compatible base URL (or set UMRS_TEST_LLM_ENDPOINT)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("UMRS_TEST_LLM_MODEL", "default"),
        help="served model name (or set UMRS_TEST_LLM_MODEL)",
    )
    args = parser.parse_args()
    if not args.endpoint:
        parser.error("pass --endpoint or set UMRS_TEST_LLM_ENDPOINT explicitly")
    return args


def main() -> None:
    args = _parse_args()
    client = OpenAI(
        base_url=args.endpoint,
        api_key=os.environ.get("OPENAI_API_KEY", "not-required"),
    )
    messages = [
        {"role": "system", "content": "You may call tools when helpful."},
        {"role": "user", "content": "square the number 1024"},
    ]
    completion = client.chat.completions.create(
        messages=messages,
        model=args.model,
        max_tokens=16 * 1024,
        tools=tools,
        tool_choice="auto",
    )
    print(completion.choices[0])


if __name__ == "__main__":
    main()
