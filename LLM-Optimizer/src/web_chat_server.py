from __future__ import annotations

import argparse
import json
import os
import threading
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from chat_token_monitor import build_engine, default_tools
from llm_optimizer.pipeline import OptimizedRequest, OptimizerEngine
from llm_optimizer.prompt_trimmer import Message


@dataclass
class SessionState:
    endpoint: str
    history: list[Message] = field(default_factory=list)
    seen_queries: set[str] = field(default_factory=set)
    turn: int = 0


class ChatRuntime:
    def __init__(self) -> None:
        self.engine, self.provider_name = build_engine()
        self.tools = default_tools()
        self.context_window_tokens = self._read_context_window_tokens()
        self._sessions: dict[str, SessionState] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _read_context_window_tokens() -> int:
        raw = os.getenv("LLM_CONTEXT_WINDOW_TOKENS", "128000").strip()
        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError("LLM_CONTEXT_WINDOW_TOKENS must be an integer") from exc
        if value <= 0:
            raise ValueError("LLM_CONTEXT_WINDOW_TOKENS must be greater than zero")
        return value

    def chat(self, session_id: str, query: str) -> dict:
        normalized_query = " ".join(query.lower().split())

        with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                state = SessionState(
                    endpoint=f"chat/web/{session_id}",
                    history=[Message(role="system", content="You are a helpful support assistant.")],
                )
                self._sessions[session_id] = state

            is_exact_repeat = normalized_query in state.seen_queries

            state.turn += 1
            state.history.append(Message(role="user", content=query))
            result = self.engine.run(
                OptimizedRequest(
                    endpoint=state.endpoint,
                    user_query=query,
                    chat_history=state.history,
                    available_tools=self.tools,
                )
            )
            state.history.append(Message(role="assistant", content=result.text))
            state.seen_queries.add(normalized_query)

            token_used = result.total_tokens > 0
            cache_status = "hit" if result.from_cache else "miss"
            llm_call_made = not result.from_cache
            llm_tokens_left = (
                self.context_window_tokens
                if result.from_cache
                else max(self.context_window_tokens - result.total_tokens, 0)
            )

            return {
                "provider": self.provider_name,
                "session_id": session_id,
                "endpoint": state.endpoint,
                "turn": state.turn,
                "assistant_text": result.text,
                "is_exact_repeat": is_exact_repeat,
                "from_cache": result.from_cache,
                "used_cache": result.from_cache,
                "cache_status": cache_status,
                "llm_call_made": llm_call_made,
                "is_semantic_reuse": result.from_cache and not is_exact_repeat,
                "similarity_score": result.similarity_score,
                "token_used": token_used,
                "new_tokens_billed": result.total_tokens,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.total_tokens,
                "context_window_tokens": self.context_window_tokens,
                "llm_tokens_left": llm_tokens_left,
                "remaining_context_tokens": llm_tokens_left,
                "intent": result.intent,
                "selected_tools": result.selected_tool_names,
            }

    def stats(self) -> list[dict]:
        return [
            {
                "endpoint": row.endpoint,
                "requests": row.requests,
                "prompt_tokens": row.prompt_tokens,
                "completion_tokens": row.completion_tokens,
                "total_tokens": row.total_tokens,
                "cache_hit_rate": round(row.cache_hit_rate, 3),
            }
            for row in self.engine.monitor.weekly_report()
        ]


class WebChatHandler(BaseHTTPRequestHandler):
    runtime = ChatRuntime()
    html_path = Path(__file__).parent / "web" / "chat.html"

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/index.html"):
            self._serve_html()
            return
        if self.path.startswith("/api/stats"):
            self._write_json(HTTPStatus.OK, {"stats": self.runtime.stats()})
            return
        if self.path.startswith("/health"):
            self._write_json(HTTPStatus.OK, {"ok": True})
            return

        self._write_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    def do_POST(self) -> None:
        if not self.path.startswith("/api/chat"):
            self._write_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})
            return

        payload = self._read_json_body()
        if payload is None:
            self._write_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json"})
            return

        session_id = str(payload.get("session_id", "default")).strip() or "default"
        query = str(payload.get("query", "")).strip()
        if not query:
            self._write_json(HTTPStatus.BAD_REQUEST, {"error": "query_required"})
            return

        try:
            result = self.runtime.chat(session_id=session_id, query=query)
            self._write_json(HTTPStatus.OK, result)
        except Exception as exc:
            self._write_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    def _serve_html(self) -> None:
        if not self.html_path.exists():
            self._write_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "html_not_found"})
            return

        content = self.html_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _read_json_body(self) -> dict | None:
        content_length = int(self.headers.get("Content-Length", "0") or "0")
        if content_length <= 0:
            return {}
        raw = self.rfile.read(content_length)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None

    def _write_json(self, status: HTTPStatus, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM web chat with semantic-cache/token visibility")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind")
    parser.add_argument("--port", type=int, default=8080, help="Port to bind")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    server = ThreadingHTTPServer((args.host, args.port), WebChatHandler)
    print(f"Web chat running at http://{args.host}:{args.port}")
    print("Open in browser and send prompts. Response metadata includes token usage and cache hit flags.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
