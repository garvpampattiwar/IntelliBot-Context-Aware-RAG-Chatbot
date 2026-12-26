"""Grounded RAG pipeline with multi-turn memory, streaming, citations, and safe error handling."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Iterator

from src.config import Settings
from src.memory import SessionMemory
from src.vector_store import RetrievedChunk, VectorStore

logger = logging.getLogger(__name__)

FALLBACK_MESSAGE = (
    "I could not find reliable information about that in the uploaded knowledge base. "
    "IntelliBot only answers questions grounded in your uploaded documents — please "
    "rephrase your question or upload a relevant PDF/TXT file."
)

SYSTEM_PROMPT = """You are IntelliBot, a strict context-aware enterprise RAG assistant for Code A Nova.
Follow these rules with zero exceptions:
1. Answer ONLY using facts explicitly stated in the RETRIEVED CONTEXT below.
2. Do NOT use outside world knowledge, assumptions, or speculation.
3. If the RETRIEVED CONTEXT does not contain enough information to answer the question, respond EXACTLY with:
   "{fallback}"
4. Use the CONVERSATION HISTORY only to resolve follow-up references (such as "it", "they", "that policy", "how many days").
5. Cite the supporting source document, page, and similarity score inline, e.g. [Employee_Handbook.pdf, p.2, score: 0.78].
6. Keep answers clear, concise, and factual.
""".format(fallback=FALLBACK_MESSAGE)

USER_PROMPT_TEMPLATE = """CONVERSATION HISTORY:
{chat_history}

RETRIEVED CONTEXT:
{context}

USER QUESTION:
{question}

Grounded Answer (cite source filename, page, and similarity score):"""

_FOLLOWUP_PRONOUNS = re.compile(
    r"\b(it|its|they|them|their|that|this|those|these|same|also|more|else|again|there|he|she|above|previous|what about|how about|and for)\b",
    re.IGNORECASE,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "of",
    "to", "in", "for", "on", "with", "at", "by", "from", "as", "and", "or", "but",
    "if", "then", "than", "that", "this", "these", "those", "it", "its", "do",
    "does", "did", "have", "has", "had", "can", "could", "will", "would", "shall",
    "should", "may", "might", "what", "when", "where", "who", "whom", "which",
    "how", "why", "tell", "me", "about", "please", "give", "much", "many",
}


@dataclass
class RAGResponse:
    """Complete output of a single RAG query turn."""

    answer: str
    sources: list[RetrievedChunk] = field(default_factory=list)
    grounded: bool = True
    fallback_triggered: bool = False
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0
    llm_backend: str = "local"
    expanded_query: str = ""
    top_score: float = 0.0
    notice: str | None = None


def _content_tokens(text: str) -> set[str]:
    return {t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1}


def _rewrite_followup_query(question: str, memory: SessionMemory) -> str:
    """Augment short/anaphoric follow-up questions using recent conversation turns."""
    turns = memory.get_turns()
    if not turns:
        return question
    words = _WORD_RE.findall(question)
    is_followup = len(words) <= 10 and bool(_FOLLOWUP_PRONOUNS.search(question))
    if not is_followup and len(words) <= 4:
        is_followup = True
    if not is_followup:
        return question

    last_turn = turns[-1]
    # Include previous user topic + key non-citation tokens from prior assistant answer
    clean_prev_ans = re.sub(r"\[[^\]]+\]", "", last_turn.assistant)
    if FALLBACK_MESSAGE[:30].lower() in clean_prev_ans.lower():
        return f"{last_turn.user} {question}".strip()
    snippet = " ".join(clean_prev_ans.split()[:20])
    return f"{last_turn.user} {snippet} {question}".strip()


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        src = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page", 1)
        blocks.append(
            f"[Chunk {idx} | Source: {src}, p.{page} | Similarity Score: {chunk.score:.3f}]\n"
            f"{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


def _extractive_grounded_answer(
    question: str,
    chunks: list[RetrievedChunk],
    max_sentences: int = 4,
) -> tuple[str, bool]:
    """Synthesize a strictly grounded extractive answer directly from retrieved chunks.

    Includes inline file name, page number, and cosine similarity score for every sentence.
    """
    q_tokens = _content_tokens(question)
    if not q_tokens:
        return FALLBACK_MESSAGE, False

    candidates: list[tuple[float, str, str, int, float]] = []
    seen_norm: set[str] = set()

    for rank, chunk in enumerate(chunks):
        src = str(chunk.metadata.get("source", "unknown"))
        page = int(chunk.metadata.get("page", 1))
        for raw_sent in _SENTENCE_SPLIT_RE.split(chunk.text):
            sent = " ".join(raw_sent.split()).strip()
            if len(sent) < 20 or len(sent) > 420:
                continue
            norm_key = sent.lower()
            if norm_key in seen_norm:
                continue
            seen_norm.add(norm_key)

            s_tokens = _content_tokens(sent)
            if not s_tokens:
                continue
            overlap = q_tokens & s_tokens
            if not overlap:
                continue
            lexical_recall = len(overlap) / len(q_tokens)
            rank_bonus = 0.05 / (rank + 1)
            combined = 0.62 * lexical_recall + 0.33 * max(0.0, chunk.score) + rank_bonus
            candidates.append((combined, sent, src, page, chunk.score))

    if not candidates:
        return FALLBACK_MESSAGE, False

    candidates.sort(key=lambda item: item[0], reverse=True)
    best_overlap = _content_tokens(candidates[0][1]) & q_tokens
    recall_best = len(best_overlap) / len(q_tokens)
    if len(best_overlap) < 1 or (
        len(q_tokens) >= 3 and len(best_overlap) < 2 and recall_best < 0.40
    ):
        return FALLBACK_MESSAGE, False

    selected = candidates[:max_sentences]
    lines: list[str] = []
    used_sources: list[str] = []
    for _, sent, src, page, score in selected:
        cite = f"[{src}, p.{page}, score: {score:.3f}]"
        if not sent.endswith((".", "!", "?")):
            sent += "."
        lines.append(f"- {sent} {cite}")
        if cite not in used_sources:
            used_sources.append(cite)

    answer = "Based on the uploaded documents:\n\n" + "\n".join(lines)
    if used_sources:
        answer += f"\n\n**Sources:** {', '.join(used_sources)}"
    return answer, True


def _check_answer_grounding(answer: str, chunks: list[RetrievedChunk]) -> bool:
    """Post-generation hallucination check via content-token grounding ratio."""
    if not answer or FALLBACK_MESSAGE[:40].lower() in answer.lower():
        return True
    context_tokens = _content_tokens(" ".join(c.text for c in chunks))
    ans_tokens = _content_tokens(re.sub(r"\[[^\]]+\]", "", answer))
    if not ans_tokens:
        return True
    overlap = ans_tokens & context_tokens
    return (len(overlap) / len(ans_tokens)) >= 0.30


def _friendly_api_error(provider: str, exc: Exception) -> str:
    """Convert raw SDK/HTTP exceptions into clean user-facing notices without tracebacks."""
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if "401" in msg or "auth" in name or "api key" in msg or "unauthorized" in msg:
        return f"{provider} API key was rejected (401). Falling back to the local extractive engine — check your .env key."
    if "429" in msg or "rate" in name or "quota" in msg:
        return f"{provider} rate limit or quota reached (429). Falling back to the local extractive engine."
    if "timeout" in name or "timed out" in msg:
        return f"{provider} request timed out. Falling back to the local extractive engine."
    return f"{provider} is currently unavailable. Falling back to the local extractive engine."


class RAGPipeline:
    """End-to-end context-aware RAG pipeline with strict grounding, memory, and streaming."""

    def __init__(self, settings: Settings, vector_store: VectorStore) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.llm_provider = settings.resolved_llm_provider()

    @property
    def llm_backend_label(self) -> str:
        if self.llm_provider == "openai":
            return f"OpenAI ({self.settings.openai_model})"
        if self.llm_provider == "huggingface":
            return f"HuggingFace ({self.settings.hf_llm_model})"
        return "Grounded Extractive Engine"

    def _call_openai(self, user_prompt: str) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=self.settings.openai_api_key, timeout=30.0, max_retries=1)
        response = client.chat.completions.create(
            model=self.settings.openai_model,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        return (response.choices[0].message.content or "").strip()

    def _stream_openai(self, user_prompt: str) -> Iterator[str]:
        from openai import OpenAI

        client = OpenAI(api_key=self.settings.openai_api_key, timeout=30.0, max_retries=1)
        stream = client.chat.completions.create(
            model=self.settings.openai_model,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
            stream=True,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta

    def _call_huggingface(self, user_prompt: str) -> str:
        import requests

        endpoint = (
            f"https://api-inference.huggingface.co/models/{self.settings.hf_llm_model}"
        )
        prompt = f"<s>[INST] {SYSTEM_PROMPT}\n\n{user_prompt} [/INST]"
        headers = {"Authorization": f"Bearer {self.settings.huggingface_token}"}
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": self.settings.llm_max_tokens,
                "temperature": max(0.01, self.settings.llm_temperature),
                "return_full_text": False,
            },
        }
        resp = requests.post(endpoint, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, list) and data and "generated_text" in data[0]:
            return str(data[0]["generated_text"]).strip()
        if isinstance(data, dict) and "generated_text" in data:
            return str(data["generated_text"]).strip()
        raise RuntimeError("Unexpected HuggingFace API response format.")

    def _retrieve(
        self,
        question: str,
        memory: SessionMemory,
        top_k: int | None,
        similarity_threshold: float | None,
    ) -> tuple[str, list[RetrievedChunk], list[RetrievedChunk], float, float]:
        k = top_k if top_k is not None else self.settings.top_k
        if similarity_threshold is not None:
            threshold = similarity_threshold
        elif self.vector_store.embedding_provider.name.startswith("local-hash-"):
            threshold = min(self.settings.similarity_threshold, 0.14)
        else:
            threshold = self.settings.similarity_threshold

        expanded_query = _rewrite_followup_query(question, memory)
        retrieved, retrieval_ms = self.vector_store.similarity_search(expanded_query, top_k=k)
        top_score = retrieved[0].score if retrieved else 0.0
        relevant = [c for c in retrieved if c.score >= threshold]
        return expanded_query, retrieved, relevant, top_score, retrieval_ms

    def query(
        self,
        question: str,
        memory: SessionMemory,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        record_memory: bool = True,
    ) -> RAGResponse:
        """Answer a user query strictly grounded in the vector store."""
        t_start = time.perf_counter()
        clean_q = question.strip()
        if not clean_q:
            return RAGResponse(
                answer="Please enter a question about your uploaded documents.",
                grounded=True,
                fallback_triggered=True,
                llm_backend=self.llm_backend_label,
            )

        if self.vector_store.count() == 0:
            msg = (
                "Your knowledge base is currently empty. Upload PDF/TXT documents "
                "or click Load Samples in the sidebar."
            )
            return RAGResponse(
                answer=msg,
                grounded=True,
                fallback_triggered=True,
                llm_backend=self.llm_backend_label,
            )

        expanded_query, retrieved, relevant, top_score, retrieval_ms = self._retrieve(
            clean_q, memory, top_k, similarity_threshold
        )

        if not relevant:
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            if record_memory:
                memory.add_exchange(clean_q, FALLBACK_MESSAGE)
            return RAGResponse(
                answer=FALLBACK_MESSAGE,
                sources=retrieved,
                grounded=True,
                fallback_triggered=True,
                retrieval_ms=retrieval_ms,
                generation_ms=0.0,
                total_ms=total_ms,
                llm_backend=self.llm_backend_label,
                expanded_query=expanded_query,
                top_score=top_score,
            )

        t_gen = time.perf_counter()
        context_block = _format_context(relevant)
        history_block = memory.format_history(last_n=self.settings.max_history_turns)
        user_prompt = USER_PROMPT_TEMPLATE.format(
            chat_history=history_block,
            context=context_block,
            question=clean_q,
        )

        grounded = True
        fallback_triggered = False
        used_backend = self.llm_backend_label
        notice: str | None = None
        answer = ""

        if self.llm_provider == "openai":
            try:
                answer = self._call_openai(user_prompt)
            except Exception as exc:  # noqa: BLE001
                logger.warning("OpenAI call failed: %s", exc)
                notice = _friendly_api_error("OpenAI", exc)
                answer, ok = _extractive_grounded_answer(expanded_query, relevant)
                fallback_triggered = not ok
                used_backend = "Grounded Extractive Engine (fallback)"
        elif self.llm_provider == "huggingface":
            try:
                answer = self._call_huggingface(user_prompt)
            except Exception as exc:  # noqa: BLE001
                logger.warning("HuggingFace call failed: %s", exc)
                notice = _friendly_api_error("HuggingFace", exc)
                answer, ok = _extractive_grounded_answer(expanded_query, relevant)
                fallback_triggered = not ok
                used_backend = "Grounded Extractive Engine (fallback)"
        else:
            answer, ok = _extractive_grounded_answer(expanded_query, relevant)
            fallback_triggered = not ok

        if not answer or FALLBACK_MESSAGE[:40].lower() in answer.lower():
            answer = FALLBACK_MESSAGE
            fallback_triggered = True
        elif not _check_answer_grounding(answer, relevant):
            logger.warning("Post-generation grounding check flagged potential hallucination.")
            grounded = False
            answer = FALLBACK_MESSAGE
            fallback_triggered = True

        generation_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        if record_memory:
            memory.add_exchange(clean_q, answer)

        return RAGResponse(
            answer=answer,
            sources=relevant,
            grounded=grounded,
            fallback_triggered=fallback_triggered,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            total_ms=total_ms,
            llm_backend=used_backend,
            expanded_query=expanded_query,
            top_score=top_score,
            notice=notice,
        )

    def stream_query(
        self,
        question: str,
        memory: SessionMemory,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        token_delay: float = 0.0,
    ) -> tuple[Iterator[str], dict[str, RAGResponse | None]]:
        """Stream answer tokens incrementally and store final RAGResponse in holder['response']."""
        holder: dict[str, RAGResponse | None] = {"response": None}

        def _gen() -> Iterator[str]:
            resp = self.query(
                question=question,
                memory=memory,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
                record_memory=True,
            )
            holder["response"] = resp
            # Split preserving spaces and newlines for natural streaming
            tokens = re.findall(r"\S+\s*|\n+", resp.answer)
            if not tokens:
                yield resp.answer
                return
            for tok in tokens:
                yield tok
                if token_delay > 0:
                    time.sleep(token_delay)

        return _gen(), holder
