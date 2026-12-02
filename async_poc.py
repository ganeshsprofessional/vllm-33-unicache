import asyncio
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM

import os
os.environ.setdefault("VLLM_CPU_KVCACHE_SPACE", "2")           # GiB

async def main():
    engine_args = AsyncEngineArgs(
        model="facebook/opt-125m",
        # model="meta-llama/Llama-3.2-1B-Instruct",
        max_model_len=256,
        enforce_eager=True,
        max_num_seqs=4,
        block_size=32,
        enable_prefix_caching=True,
        # load_format="dummy",  # skip real weight loading for trace/KV studies
    )

    engine = AsyncLLM.from_engine_args(engine_args)

    prompt = "Explain KV cache eviction policies in one sentence."
    sampling_params = SamplingParams(temperature=0.0, max_tokens=128)
    request_id = "id_0_turn_1"

    try:
        async for output in engine.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=request_id,
        ):
            if not output.finished:
                print("Not finished yet, waiting for more output...")
                continue

            for i, output in enumerate(output.outputs):
                print(f"Partial: {output.text}")
            # if output.finished:
            #     print(f"[{output.request_id}] Finished: {output.outputs[0].text}")
    finally:
        engine.shutdown()


if __name__ == "__main__":
    asyncio.run(main())