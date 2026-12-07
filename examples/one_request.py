import asyncio
import json
from dataclasses import asdict

import httpx

from llm_bench.client import run_inference


async def main():

    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:11434",
        trust_env=False,
    ) as client:

        result = await run_inference(
            client,
            model="qwen2.5:7b-instruct-q4_K_M",
            prompt="请用300字左右介绍计算机操作系统的主要功能。",
            max_tokens=256,
            temperature=0,
            timeout_s=180,
        )

    report = asdict(result)

    report["success"] = result.success

    print(json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ))

    if not result.success:
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())