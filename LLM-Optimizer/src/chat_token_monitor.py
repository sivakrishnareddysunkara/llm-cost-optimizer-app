from __future__ import annotations

from datetime import datetime, timezone

from llm_optimizer.config import AzureOpenAIConfig, OpenAIConfig, RedisConfig, use_azure_openai_from_env
from llm_optimizer.metrics import TokenUsageMonitor
from llm_optimizer.openai_adapters import (
    AzureOpenAIEmbeddingProvider,
    AzureOpenAILLMClient,
    OpenAIEmbeddingProvider,
    OpenAILLMClient,
)
from llm_optimizer.pipeline import OptimizedRequest, OptimizerEngine
from llm_optimizer.prompt_trimmer import Message, PromptTrimmer
from llm_optimizer.redis_cache import RedisSemanticCache


def build_engine() -> tuple[OptimizerEngine, str]:
    redis_config = RedisConfig.from_env()

    if use_azure_openai_from_env():
        azure_config = AzureOpenAIConfig.from_env()
        embedding_provider = AzureOpenAIEmbeddingProvider(
            endpoint=azure_config.endpoint,
            api_version=azure_config.api_version,
            deployment=azure_config.embedding_deployment,
            aad_scope=azure_config.aad_scope,
        )
        llm_client = AzureOpenAILLMClient(
            endpoint=azure_config.endpoint,
            api_version=azure_config.api_version,
            deployment=azure_config.chat_deployment,
            aad_scope=azure_config.aad_scope,
        )
        provider_name = "azure-openai"
    else:
        openai_config = OpenAIConfig.from_env()
        embedding_provider = OpenAIEmbeddingProvider(
            api_key=openai_config.api_key,
            model=openai_config.embedding_model,
            base_url=openai_config.base_url,
        )
        llm_client = OpenAILLMClient(
            api_key=openai_config.api_key,
            model=openai_config.chat_model,
            base_url=openai_config.base_url,
        )
        provider_name = "openai"

    cache = RedisSemanticCache(
        embedding_provider=embedding_provider,
        redis_url=redis_config.redis_url,
        similarity_threshold=redis_config.similarity_threshold,
        max_entries=redis_config.max_entries,
        namespace=redis_config.namespace,
        redis_auth_mode=redis_config.auth_mode,
        redis_entra_username=redis_config.entra_username,
        redis_aad_scope=redis_config.entra_scope,
    )
    engine = OptimizerEngine(
        llm_client=llm_client,
        cache=cache,
        trimmer=PromptTrimmer(max_history_messages=10, summary_max_chars=700),
        monitor=TokenUsageMonitor(),
    )
    return engine, provider_name


def default_tools() -> dict[str, dict]:
    return {
        "refund_lookup": {
            "description": "Retrieve refund state and payout timeline for a customer",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string"},
                    "invoice_id": {"type": "string"},
                },
                "required": ["customer_id"],
            },
        },
        "invoice_reader": {
            "description": "Fetch invoice metadata, line items, and payment status",
            "parameters": {
                "type": "object",
                "properties": {
                    "invoice_id": {"type": "string"},
                },
                "required": ["invoice_id"],
            },
        },
        "account_notes": {
            "description": "Fetch account support notes and previous agent actions",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string"},
                },
                "required": ["customer_id"],
            },
        },
    }


def make_endpoint() -> str:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    return f"chat/live/{run_id}"


def print_help() -> None:
    print("Commands: /stats, /new, /exit")


def print_turn(index: int, result) -> None:
    print(
        {
            "turn": index,
            "from_cache": result.from_cache,
            "token_used": result.total_tokens > 0,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.total_tokens,
            "similarity_score": result.similarity_score,
            "intent": result.intent,
            "selected_tools": result.selected_tool_names,
        }
    )


def main() -> None:
    engine, provider_name = build_engine()
    tools = default_tools()
    endpoint = make_endpoint()
    turn = 0

    history: list[Message] = [Message(role="system", content="You are a helpful support assistant.")]

    print(f"Provider: {provider_name}")
    print(f"Session endpoint: {endpoint}")
    print_help()

    while True:
        try:
            query = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not query:
            continue

        if query == "/exit":
            print("Exiting.")
            break

        if query == "/new":
            endpoint = make_endpoint()
            history = [Message(role="system", content="You are a helpful support assistant.")]
            turn = 0
            print(f"Started new session endpoint: {endpoint}")
            continue

        if query == "/stats":
            print("weekly_report:")
            for row in engine.monitor.weekly_report():
                print(
                    {
                        "endpoint": row.endpoint,
                        "requests": row.requests,
                        "total_tokens": row.total_tokens,
                        "cache_hit_rate": round(row.cache_hit_rate, 2),
                    }
                )
            continue

        turn += 1
        history.append(Message(role="user", content=query))

        result = engine.run(
            OptimizedRequest(
                endpoint=endpoint,
                user_query=query,
                chat_history=history,
                available_tools=tools,
            )
        )

        history.append(Message(role="assistant", content=result.text))
        print(f"Assistant: {result.text}")
        print_turn(turn, result)


if __name__ == "__main__":
    main()
