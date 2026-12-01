"""Run Minibase/NER-Standard named entity extraction on local text."""

import argparse
import json
from pathlib import Path

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[3] / "model_weights" / "NER-Standard" / "model.gguf"
)
CONTEXT_SIZE = 2048
ENTITY_TYPES = {"PER", "ORG", "LOC", "MISC"}


class NamedEntityRecognizer:
    """Load the GGUF once and reuse it for sequential extraction calls."""

    def __init__(
        self, model_path: str | Path = DEFAULT_MODEL_PATH, *,
        n_gpu_layers: int = 0, n_threads: int | None = None,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"NER-Standard GGUF not found at {model_path}")
        try:
            from llama_cpp import Llama, LlamaGrammar
        except ImportError as exc:
            raise ImportError(
                "NER requires the inference extra. Run uv sync --extra inference."
            ) from exc

        self._model = Llama(
            model_path=str(model_path), n_ctx=CONTEXT_SIZE,
            n_gpu_layers=n_gpu_layers, n_threads=n_threads,
            n_threads_batch=n_threads, verbose=False,
        )
        self._grammar_type = LlamaGrammar
        self._entity_grammar = None

    def close(self) -> None:
        """Release llama.cpp resources before the process exits."""
        self._model.close()

    def extract_entities(self, text: str, *, max_tokens: int = 512) -> dict[str, list[str]]:
        """Return entity names grouped by PER, ORG, LOC, or MISC."""
        if not 1 <= max_tokens < CONTEXT_SIZE:
            raise ValueError(f"max_tokens must be between 1 and {CONTEXT_SIZE - 1}")
        if not text.strip():
            return {}

        prompt = (
            "Extract all named entities from the following text. Return them in JSON format "
            "with entity types as keys and lists of entities as values.\n\n"
            f"Input: {text}\n\nResponse: "
        )
        prompt_tokens = self._model.tokenize(prompt.encode("utf-8"))
        if len(prompt_tokens) + max_tokens > CONTEXT_SIZE:
            raise ValueError(
                f"The prompt uses {len(prompt_tokens)} tokens and reserves {max_tokens} "
                f"for output, exceeding the {CONTEXT_SIZE}-token context. "
                "Use a shorter text chunk or a smaller output budget."
            )

        try:
            return self._complete(prompt_tokens, max_tokens)
        except ValueError:
            if self._entity_grammar is None:
                schema = {
                    "type": "object",
                    "properties": {
                        label: {"type": "array", "items": {"type": "string", "minLength": 1}}
                        for label in ("PER", "ORG", "LOC", "MISC")
                    },
                    "additionalProperties": False,
                }
                self._entity_grammar = self._grammar_type.from_json_schema(
                    json.dumps(schema), verbose=False
                )
            return self._complete(prompt_tokens, max_tokens, grammar=self._entity_grammar)

    def _complete(
        self, prompt_tokens: list[int], max_tokens: int, *, grammar=None
    ) -> dict[str, list[str]]:
        completion = self._model.create_completion(
            prompt_tokens, max_tokens=max_tokens, temperature=0.0, grammar=grammar
        )["choices"][0]
        if completion["finish_reason"] == "length":
            raise ValueError("NER-Standard reached the output limit. Increase max_tokens.")
        try:
            entities = json.loads(completion["text"])
        except json.JSONDecodeError as exc:
            raise ValueError("NER-Standard returned invalid JSON.") from exc

        if not isinstance(entities, dict) or any(
            label not in ENTITY_TYPES
            or not isinstance(names, list)
            or any(not isinstance(name, str) or not name.strip() for name in names)
            for label, names in entities.items()
        ):
            raise ValueError("NER-Standard returned an invalid entity mapping.")
        return entities


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", help="Text to extract entities from")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args()

    recognizer = NamedEntityRecognizer(args.model_path)
    entities = recognizer.extract_entities(args.text, max_tokens=args.max_tokens)
    print(json.dumps(entities, ensure_ascii=False))


if __name__ == "__main__":
    main()
