"""Tiered LLM routing: GPT, Claude, and Llama via LangChain."""

from abc import ABC, abstractmethod

import structlog
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser

from app.config import Settings, get_settings
from app.models.schemas import LLMTier

logger = structlog.get_logger(__name__)

RAG_SYSTEM_PROMPT = """You are a knowledgeable document assistant. Answer the user's question using the context below.

Rules:
- Answer directly and confidently from the context.
- Include specific names, dates, numbers, and facts from the context.
- Do not apologize or say you lack context — the context is provided below.
- If the context does not contain the answer, say: "The uploaded documents do not mention this." and stop.

Context:
{context}
"""

NO_CONTEXT_MESSAGE = (
  "I couldn't find relevant content in your uploaded documents for this question. "
  "Make sure documents are fully processed (green ✓ status), select the right document, "
  "or try rephrasing your question."
)


class ModelRouter:
  """Routes queries to appropriate LLM tier based on complexity and config."""

  def __init__(self, settings: Settings | None = None) -> None:
    self._settings = settings or get_settings()

  def select_tier(self, query: str, requested: LLMTier = LLMTier.AUTO) -> str:
    if requested != LLMTier.AUTO:
      return requested.value

    # Heuristic: longer/complex queries -> Claude, medium -> GPT, simple -> Llama
    word_count = len(query.split())
    if word_count > 50 or any(kw in query.lower() for kw in ("analyze", "compare", "summarize", "explain")):
      if self._settings.anthropic_api_key:
        return "claude"
    if word_count > 20 and self._settings.openai_api_key:
      return "gpt"
    return "llama"

  def get_model(self, tier: str) -> BaseChatModel:
    if tier == "claude":
      return self._get_claude()
    if tier == "gpt":
      return self._get_gpt()
    return self._get_llama()

  def _get_gpt(self) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    if not self._settings.openai_api_key:
      raise ValueError("OPENAI_API_KEY required for GPT tier")
    return ChatOpenAI(
      api_key=self._settings.openai_api_key,
      model=self._settings.openai_chat_model,
      temperature=0.1,
    )

  def _get_claude(self) -> BaseChatModel:
    from langchain_anthropic import ChatAnthropic

    if not self._settings.anthropic_api_key:
      logger.warning("claude_unavailable", fallback="gpt")
      return self._get_gpt()
    return ChatAnthropic(
      api_key=self._settings.anthropic_api_key,
      model=self._settings.anthropic_chat_model,
      temperature=0.1,
    )

  def _get_llama(self) -> BaseChatModel:
    try:
      from langchain_ollama import ChatOllama
    except ImportError:
      raise ValueError(
        "Ollama not available. Install langchain-ollama or configure OPENAI_API_KEY."
      )

    return ChatOllama(
      base_url=self._settings.ollama_base_url,
      model=self._settings.ollama_model,
      temperature=0.1,
    )


class RAGChain:
  def __init__(self, router: ModelRouter | None = None) -> None:
    self._router = router or ModelRouter()
    self._parser = StrOutputParser()

  def generate(
    self,
    query: str,
    context_chunks: list[str],
    llm_tier: LLMTier = LLMTier.AUTO,
  ) -> tuple[str, str]:
    if not context_chunks:
      return NO_CONTEXT_MESSAGE, "no-context"

    tier = self._router.select_tier(query, llm_tier)
    context = "\n\n---\n\n".join(context_chunks)
    if not context.strip():
      return NO_CONTEXT_MESSAGE, "no-context"

    prompt = RAG_SYSTEM_PROMPT.format(context=context)

    try:
      model = self._router.get_model(tier)
      messages = [
        SystemMessage(content=prompt),
        HumanMessage(content=query),
      ]
      response = model.invoke(messages)
      answer = self._parser.invoke(response)
      model_name = getattr(model, "model_name", None) or getattr(model, "model", tier)
      return answer, str(model_name)
    except Exception as exc:
      logger.error("llm_generation_failed", tier=tier, error=str(exc))
      return self._fallback_answer(query, context_chunks), f"fallback-{tier}"

  @staticmethod
  def _fallback_answer(query: str, chunks: list[str]) -> str:
    if not chunks:
      return NO_CONTEXT_MESSAGE
    preview = chunks[0][:500]
    return f"Based on the retrieved documents:\n\n{preview}"
