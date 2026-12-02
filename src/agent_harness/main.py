import json

from agent_harness.models.ollama import OllamaClient


def main() -> None:
    model = OllamaClient(model="qwen3:4b")

    response = model.generate(
        "Explain how distributed caching works in detail."
    )

    # Input processing metrics
    input_tokens = response.get("prompt_eval_count", 0)
    prefill_seconds = (
        response.get("prompt_eval_duration", 0) / 1e9
    )

    # Output generation metrics
    output_tokens = response.get("eval_count", 0)
    generation_seconds = (
        response.get("eval_duration", 0) / 1e9
    )

    prefill_speed = (
        input_tokens / prefill_seconds
        if prefill_seconds > 0 else 0
    )

    generation_speed = (
        output_tokens / generation_seconds
        if generation_seconds > 0 else 0
    )

    print(response["message"]["content"])

    print("\n--- Inference Metrics ---")
    print(f"Input tokens: {input_tokens}")
    print(f"Output tokens: {output_tokens}")
    print(f"Prefill time: {prefill_seconds:.2f}s")
    print(f"Generation time: {generation_seconds:.2f}s")
    print(f"Prefill speed: {prefill_speed:.2f} tok/s")
    print(f"Generation speed: {generation_speed:.2f} tok/s")












if __name__ == "__main__":
    main()