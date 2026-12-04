"""Exercise tool-call parsing against an explicitly selected test endpoint."""

import argparse
import os
import re

from openai import OpenAI


def square_the_number(input_num: float) -> dict:
    return {"result": input_num**2}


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


def extract_input_num(text: str) -> float | None:
    match = re.search(r"<parameter=input_num>\s*(.*?)\s*</parameter>", text)
    return float(match.group(1)) if match else None


def main() -> None:
    args = _parse_args()
    client = OpenAI(
        base_url=args.endpoint,
        api_key=os.environ.get("OPENAI_API_KEY", "not-required"),
    )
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
                            "description": "input number to square",
                        }
                    },
                },
            },
        }
    ]
    messages = [{"role": "user", "content": "square the number 1024"}]
    completion = client.chat.completions.create(
        messages=messages,
        model=args.model,
        tools=tools,
    )

    choice = completion.choices[0]
    print(choice)
    content = choice.message.content or ""
    if "<tool_call>" in content:
        input_num = extract_input_num(content)
        if input_num is not None:
            result = square_the_number(input_num)
            print("Tool result:", result)


if __name__ == "__main__":
    main()
