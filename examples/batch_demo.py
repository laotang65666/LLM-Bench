import asyncio

import httpx

from llm_bench.runner import run_batch
from llm_bench.stats import summarize_requests

class MockStream(httpx.AsyncByteStream):

    async def __aiter__(self):

        # First token
        await asyncio.sleep(0.10)

        yield b'{"response":"A","done":false}\n'

        # Second token
        await asyncio.sleep(0.05)

        yield b'{"response":"B","done":false}\n'

        # Third token
        await asyncio.sleep(0.05)

        yield b'{"response":"C","done":true,"eval_count":3}\n'

def handler(request):

    return httpx.Response(
        200,
        stream=MockStream(),
    )        

async def main():

    async with httpx.AsyncClient(
        base_url="http://test.invalid",
        transport=httpx.MockTransport(handler),
    ) as client:

        # Run two experiments
        for concurrency in [1, 2]:

            # Execute batch inference
            batch = await run_batch(
                client=client,
                model="demo",
                prompts=list("ABCDEF"),
                concurrency=concurrency,
            )

            # Calculate performance statistics
            s = summarize_requests(
                batch.results,
                batch.elapsed_s,
            )

            # Print performance report
            print(f"\nConcurrency: {concurrency}")

            print(
                f"Success: "
                f"{s.successful_requests}/{s.total_requests}"
            )

            print(f"Elapsed: {s.elapsed_s:.3f} s")

            print(f"RPS: {s.requests_per_second:.2f}")

            print(
                f"Output: "
                f"{s.output_tokens_per_second:.2f} tokens/s"
            )

            print(f"Mean TTFT: {s.ttft.mean:.2f} ms")

            print(f"Mean TPOT: {s.tpot.mean:.2f} ms/token")

            print(
                f"Mean latency: "
                f"{s.client_duration.mean:.2f} ms"
            )


if __name__ == "__main__":
    asyncio.run(main())