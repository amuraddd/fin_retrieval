"""Local inference for question-aware summaries and retrieval embeddings."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from numpy.typing import NDArray

WEIGHTS_DIR = Path(__file__).resolve().parents[2] / "model_weights"
BORIS = "opencerebral/Boris-2-Think"
GPT_X3 = "AxiomicLabs/GPT-X3-150M"
EMBEDDING_GEMMA = "google/embeddinggemma-300m"
# Both publishers document a 2,048-token training context.
SUMMARY_CONTEXT_TOKENS = 2048
EMBEDDING_DIMENSION = 768
logger = logging.getLogger(__name__)


def _model_path(weights_dir: str | Path, model_id: str) -> Path:
    path = Path(weights_dir).resolve() / model_id.rsplit("/", 1)[1]
    if not (path / "model.safetensors").is_file():
        raise FileNotFoundError(f"Missing local weights for {model_id} in {path}")
    return path


class QuestionSummarizer:
    """Generate a question-aware summary from one or more retrieved chunks."""

    def __init__(
        self,
        model_id: Literal["opencerebral/Boris-2-Think", "AxiomicLabs/GPT-X3-150M"] = BORIS,
        *,
        weights_dir: str | Path = WEIGHTS_DIR,
        device: str = "cpu",
    ) -> None:
        if model_id not in {BORIS, GPT_X3}:
            raise ValueError(f"Unsupported summarization model: {model_id}")

        path = _model_path(weights_dir, model_id)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            trust_remote_code=True,
            use_safetensors=True,
            dtype=torch.float32,
        ).to(device).eval()
        if model_id == GPT_X3:
            self._enable_gpt_x3_cache()

    def _enable_gpt_x3_cache(self) -> None:
        # Newer Transformers passes the checkpoint's cache under a new keyword.
        prepare = self._model.prepare_inputs_for_generation

        def prepare_inputs(input_ids, past_key_values=None, *, cache=None, **kwargs):
            return prepare(
                input_ids, past_key_values=cache if cache is not None else past_key_values, **kwargs
            )

        self._model.prepare_inputs_for_generation = prepare_inputs

    @property
    def tokenizer(self):
        """Tokenizer used to count the summarization model's input and output tokens."""
        return self._tokenizer

    def contextualize_chunk(
        self, chunk: str, *, document_name: str, page_number: int, context: str
    ) -> str:
        """Generate a query-independent 50–100 token description of a filing chunk."""
        if self.model_id != GPT_X3:
            raise ValueError("Contextual chunk summaries use GPT-X3-150M")
        prompt = (
            "Write a grounded contextual summary of the target excerpt in 50–100 tokens. "
            "Use the filing context to identify the company, period, topic, and references "
            "when supported. Preserve reported figures and units. Leave comparison periods "
            "unspecified if the target excerpt gives no dates for them.\n\n"
            f"Filing: {document_name}\nPage index: {page_number}\n"
            f"Surrounding filing context:\n{context}\n\n"
            f"Target excerpt:\n{chunk}\n\nContextual summary:"
        )
        summary = self._generate(
            prompt, max_new_tokens=100, min_new_tokens=55, no_repeat_ngram_size=6
        ).strip()
        summary_tokens = len(self._tokenizer.encode(summary, add_special_tokens=False))
        if not 50 <= summary_tokens <= 100:
            raise ValueError(f"Expected a 50–100 token contextual summary, got {summary_tokens}")
        return summary

    def summarize_document(self, document_name: str, context: str) -> str:
        """Generate one reusable summary from representative excerpts of a filing."""
        def encode(text: str) -> list[int]:
            return self._tokenizer.encode(text, add_special_tokens=False, verbose=False)

        evidence_ids = encode(context)[:1300]
        evidence = self._tokenizer.decode(evidence_ids)
        prompt = (
            "Describe this filing in a single grounded paragraph of 50–100 tokens. "
            "Identify the company, reporting period, and main topics when stated. "
            "Preserve material reported values and their units.\n\n"
            f"Filing: {document_name}\n\nFiling excerpts:\n{evidence}"
        )
        if self.model_id == BORIS:
            prompt = self._tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            summary = self._generate(
                prompt, max_new_tokens=240,
                stop_strings=["<|im_end|>"], tokenizer=self._tokenizer,
            ).split("<|im_end|>", 1)[0]
            summary = re.sub(r"<think>.*?(?:</think>|\Z)", "", summary, flags=re.DOTALL)
            summary = re.sub(r"^\s*Final answer:\s*", "", summary, flags=re.IGNORECASE)
        else:
            summary = self._generate(
                prompt + "\n\nFiling summary:",
                max_new_tokens=100, min_new_tokens=55, no_repeat_ngram_size=6,
            )

        summary = summary.strip()
        if len(encode(summary)) < 50:
            # Retain any generated text and fill a short output with grounded evidence.
            logger.warning("Short %s summary for %s; adding source excerpts", self.model_id, document_name)
            summary = f"{summary}\n\nFiling excerpt: {evidence}".strip()
        return self._tokenizer.decode(encode(summary)[:100]).strip()

    def summarize(
        self, question: str, chunks: str | Sequence[str], *, max_new_tokens: int = 200
    ) -> str:
        """Summarize the supplied evidence, raising if it exceeds the token budget."""
        if isinstance(chunks, str):
            chunks = [chunks]
        passages = [chunk.strip() for chunk in chunks if chunk.strip()]
        if not question.strip() or not passages:
            raise ValueError("Provide a nonblank question and at least one nonblank chunk")
        if not 0 < max_new_tokens < SUMMARY_CONTEXT_TOKENS:
            raise ValueError("max_new_tokens must be between 1 and 2047")

        context = "\n\n".join(passages)
        prompt = (
            "Summarize the evidence relevant to the question. Preserve reported figures, "
            "units, and dates. If the excerpts contain no relevant evidence, say so.\n\n"
            f"Question: {question.strip()}\n\n"
            f"Filing excerpts:\n{context}"
        )
        if self.model_id == BORIS:
            prompt = self._tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            stop = "<|im_end|>"
        else:
            prompt += "\n\nSummary:"
            stop = "\n\n"

        summary = self._generate(
            prompt, max_new_tokens=max_new_tokens, stop_strings=[stop], tokenizer=self._tokenizer
        ).split(stop, 1)[0]
        if self.model_id == BORIS:
            summary = re.sub(r"<think>.*?(?:</think>|\Z)", "", summary, flags=re.DOTALL)
            summary = re.sub(r"^\s*Final answer:\s*", "", summary, flags=re.IGNORECASE)
        return summary.strip()

    def _generate(self, prompt: str, *, max_new_tokens: int, **generation_options) -> str:
        inputs = self._tokenizer(prompt, return_tensors="pt", add_special_tokens=False, verbose=False)
        prompt_length = inputs["input_ids"].shape[-1]
        if prompt_length + max_new_tokens > SUMMARY_CONTEXT_TOKENS:
            raise ValueError(
                f"The prompt uses {prompt_length} tokens. "
                f"Reduce the supplied chunks to fit the {SUMMARY_CONTEXT_TOKENS - max_new_tokens} "
                "token input budget."
            )

        with self._torch.inference_mode():
            output = self._model.generate(
                **inputs.to(self._model.device),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self._model.config.pad_token_id,
                **generation_options,
            )
        return self._tokenizer.decode(
            output[0, prompt_length:], skip_special_tokens=True
        )

    def _response_prompt(self, instruction: str, continuation: str) -> str:
        if self.model_id == BORIS:
            return self._tokenizer.apply_chat_template(
                [{"role": "user", "content": instruction}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return f"{instruction}\n\n{continuation}"

    def response_fits(self, instruction: str, continuation: str, max_new_tokens: int) -> bool:
        """Check the full formatted prompt and output allowance against the context."""
        tokens = self._tokenizer.encode(
            self._response_prompt(instruction, continuation),
            add_special_tokens=False,
            verbose=False,
        )
        return len(tokens) + max_new_tokens <= SUMMARY_CONTEXT_TOKENS

    def generate_response(
        self, instruction: str, *, continuation: str, max_new_tokens: int
    ) -> str:
        """Generate an instruction response with the checkpoint's prompt format."""
        prompt = self._response_prompt(instruction, continuation)
        if self.model_id == GPT_X3:
            return (continuation + self._generate(prompt, max_new_tokens=max_new_tokens)).strip()
        response = self._generate(
            prompt,
            max_new_tokens=max_new_tokens,
            stop_strings=["<|im_end|>"],
            tokenizer=self._tokenizer,
        ).split("<|im_end|>", 1)[0]
        response = response.rsplit("</think>", 1)[-1].split("<think>", 1)[0]
        return re.sub(r"^\s*Final answer:\s*", "", response, flags=re.IGNORECASE).strip()


class EmbeddingGemma:
    """Return normalized 768-dimensional retrieval embeddings in input order."""

    def __init__(
        self, *, weights_dir: str | Path = WEIGHTS_DIR, device: str = "cpu"
    ) -> None:
        path = _model_path(weights_dir, EMBEDDING_GEMMA)
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(str(path), device=device, local_files_only=True)

    def embed_queries(
        self, queries: str | Sequence[str], *, batch_size: int = 32
    ) -> NDArray:
        """Encode questions with the checkpoint's retrieval-query prompt."""
        texts = [queries] if isinstance(queries, str) else list(queries)
        return self._encode(texts, batch_size, self._model.encode_query)

    def embed_documents(
        self, chunks: str | Sequence[str], *, batch_size: int = 32
    ) -> NDArray:
        """Encode chunks with the checkpoint's retrieval-document prompt."""
        texts = [chunks] if isinstance(chunks, str) else list(chunks)
        return self._encode(texts, batch_size, self._model.encode_document)

    @staticmethod
    def _encode(
        texts: list[str], batch_size: int, encode: Callable[..., NDArray]
    ) -> NDArray:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if not texts:
            import numpy as np

            return np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)
        return encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
