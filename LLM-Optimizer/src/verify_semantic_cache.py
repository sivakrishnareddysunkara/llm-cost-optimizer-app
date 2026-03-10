from __future__ import annotations

from datetime import datetime, timezone

from llm_optimizer.config import AzureOpenAIConfig, OpenAIConfig, RedisConfig, use_azure_openai_from_env
from llm_optimizer.embeddings import LocalEmbeddingProvider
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


def _build_engine() -> tuple[OptimizerEngine, PromptTrimmer, object, float, str]:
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

    trimmer = PromptTrimmer(max_history_messages=8, summary_max_chars=650)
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
        trimmer=trimmer,
        monitor=TokenUsageMonitor(),
    )
    return engine, trimmer, embedding_provider, redis_config.similarity_threshold, provider_name


def _print_result(index: int, query: str, result) -> None:
    print(
        {
            "step": index,
            "query": query,
            "from_cache": result.from_cache,
            "similarity_score": result.similarity_score,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.total_tokens,
            "token_used": result.total_tokens > 0,
        }
    )


def main() -> None:
    engine, trimmer, embedding_provider, threshold, provider_name = _build_engine()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    endpoint = f"support/billing/verification-{run_id}"

    tools = {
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
    }

    history = [
        Message(role="system", content="You are a billing support agent."),
        Message(role="user", content="I was charged twice and need help."),
        Message(role="assistant", content="I can help with that. Share your customer id."),
    ]

    query_one = "Please check whether I have a duplicate charge on my latest invoice."
    query_two = "Can you verify if my most recent invoice has a duplicate charge?"

    result_one = engine.run(
        OptimizedRequest(
            endpoint=endpoint,
            user_query=query_one,
            chat_history=history,
            available_tools=tools,
        )
    )
    result_two = engine.run(
        OptimizedRequest(
            endpoint=endpoint,
            user_query=query_two,
            chat_history=history,
            available_tools=tools,
        )
    )

    _print_result(1, query_one, result_one)
    _print_result(2, query_two, result_two)

    semantic_score = LocalEmbeddingProvider.cosine_similarity(
        embedding_provider.embed(query_one),
        embedding_provider.embed(query_two),
    )
    print(
        {
            "provider": provider_name,
            "endpoint": endpoint,
            "semantic_similarity": round(semantic_score, 4),
            "threshold": threshold,
        }
    )

    pass_token_behavior = result_one.total_tokens > 0 and result_two.total_tokens == 0
    pass_semantic_reuse = result_two.from_cache

    print("\nverification_summary:")
    print(
        {
            "llm_called_on_first_request": not result_one.from_cache,
            "cache_used_on_semantic_repeat": result_two.from_cache,
            "no_new_tokens_on_second_request": result_two.total_tokens == 0,
            "overall_pass": pass_token_behavior and pass_semantic_reuse,
        }
    )

    print("\nweekly_report:")
    for row in engine.monitor.weekly_report():
        print(
            {
                "endpoint": row.endpoint,
                "requests": row.requests,
                "total_tokens": row.total_tokens,
                "cache_hit_rate": round(row.cache_hit_rate, 2),
            }
        )


if __name__ == "__main__":
    main()
