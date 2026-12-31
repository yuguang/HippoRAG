"""Fully local demo on Apple Silicon. Start the servers first: scripts/vllm_metal.sh"""
import os

from _shared import run_demo
from hipporag.utils.config_utils import BaseConfig


# Small models often return entities as {"entity": ..., "type": ...} objects, which OpenIE cannot
# parse. vLLM enforces this schema while generating. HippoRAG sends the same response_format for
# entity and triple extraction, so both fields are required and each step reads the one it needs.
STRING = {"type": "string"}
TRIPLE = {"type": "array", "items": STRING, "minItems": 3, "maxItems": 3}
OPENIE_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "openie",
        "schema": {
            "type": "object",
            "properties": {
                "named_entities": {"type": "array", "items": STRING},
                "triples": {"type": "array", "items": TRIPLE},
            },
            "required": ["named_entities", "triples"],
            "additionalProperties": False,
        },
    },
}


if __name__ == "__main__":
    # A dedicated dummy key keeps a real OPENAI_API_KEY from being sent to the local servers.
    os.environ.setdefault("LOCAL_VLLM_API_KEY", "local-placeholder")
    run_demo(
        global_config=BaseConfig(response_format=OPENIE_RESPONSE_FORMAT),
        save_dir="outputs/demo_vllm_metal",
        llm_model_name=os.getenv("LLM_MODEL", "mlx-community/Qwen3.5-9B-MLX-4bit"),
        llm_base_url=f"http://localhost:{os.getenv('LLM_PORT', '6578')}/v1",
        llm_api_key_env="LOCAL_VLLM_API_KEY",
        embedding_model_name=os.getenv("EMBED_MODEL", "mlx-community/Qwen3-Embedding-0.6B-8bit"),
        embedding_provider="openai",
        embedding_base_url=f"http://localhost:{os.getenv('EMBED_PORT', '6579')}/v1",
        embedding_api_key_env="LOCAL_VLLM_API_KEY",
    )
