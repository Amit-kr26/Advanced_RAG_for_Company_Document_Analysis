import json
import logging
import re
from functools import lru_cache

from openai import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from pydantic import ValidationError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    stop_after_delay,
    wait_exponential_jitter,
)

logger = logging.getLogger(__name__)

RETRYABLE = (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)


@lru_cache(maxsize=2)
def _local_embedder(model_name, cache_dir):
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=model_name, cache_dir=cache_dir)


def extract_json(content):
    """Drop reasoning tags, code fences and chatter around the JSON object."""
    text = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if 0 <= start < end else content


class LLMClient:
    def __init__(self, settings):
        self.settings = settings
        common = {"timeout": settings.llm_timeout_s, "max_retries": 0}
        self.client = OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url, **common)
        self.embedding_client = None
        if settings.embedding_backend == "api":
            self.embedding_client = OpenAI(api_key=settings.embedding_api_key, base_url=settings.embedding_base_url, **common)

    @retry(
        wait=wait_exponential_jitter(initial=1.0, max=20.0),
        stop=stop_after_attempt(4),
        retry=retry_if_exception_type(RETRYABLE),
        reraise=True,
    )
    def _embed_batch(self, texts, model, dimensions):
        kwargs = {"input": texts, "model": model}
        if dimensions is not None:
            kwargs["dimensions"] = dimensions
        try:
            response = self.embedding_client.embeddings.create(**kwargs)
        except BadRequestError as exc:
            if dimensions is not None:
                raise RuntimeError(f"Embedding provider rejected dimensions={dimensions} for model {model}") from exc
            raise
        if len(response.data) != len(texts):
            raise RuntimeError("Embedding response count does not match input count")
        ordered = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in ordered] != list(range(len(texts))):
            raise RuntimeError("Embedding response indices are incomplete")
        return [item.embedding for item in ordered]

    def embed_texts(self, texts):
        if not isinstance(texts, list) or not texts:
            raise ValueError("Input must be a non-empty list of strings")
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Every input must be a non-empty string")
        if self.settings.embedding_backend == "local":
            return [vector.tolist() for vector in self._local().passage_embed(texts)]
        embeddings = []
        batch_size = 100
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            embeddings.extend(
                self._embed_batch(batch, self.settings.embedding_model, self.settings.embedding_dimensions)
            )
        if len(embeddings) != len(texts):
            raise RuntimeError(f"Embedding count {len(embeddings)} != input count {len(texts)}")
        return embeddings

    def embed_query(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Query must be a non-empty string")
        if self.settings.embedding_backend == "local":
            return next(iter(self._local().query_embed(text))).tolist()
        result = self._embed_batch([text], self.settings.embedding_model, self.settings.embedding_dimensions)
        if not result:
            raise RuntimeError("Embedding provider returned no vectors")
        return result[0]

    def _local(self):
        return _local_embedder(self.settings.embedding_model, str(self.settings.model_cache_dir))

    @staticmethod
    def _strict_schema(schema):
        schema = json.loads(json.dumps(schema))
        stack = [schema]
        definitions = schema.get("$defs", {})
        stack.extend(definitions.values())
        while stack:
            node = stack.pop()
            if not isinstance(node, dict):
                continue
            properties = node.get("properties")
            if isinstance(properties, dict):
                node["required"] = list(properties.keys())
                node["additionalProperties"] = False
                for child in properties.values():
                    stack.append(child)
            for key in ("items", "anyOf", "allOf", "oneOf"):
                child = node.get(key)
                if isinstance(child, list):
                    stack.extend(child)
                elif isinstance(child, dict):
                    stack.append(child)
            if isinstance(node.get("$ref"), str):
                name = node["$ref"].rsplit("/", 1)[-1]
                if name in definitions and definitions[name] not in stack:
                    stack.append(definitions[name])
            node.pop("default", None)
        return schema

    @retry(
        wait=wait_exponential_jitter(initial=1.0, max=20.0),
        stop=stop_after_attempt(4) | stop_after_delay(240),
        retry=retry_if_exception_type(RETRYABLE),
        reraise=True,
    )
    def _create_completion(self, messages, response_model, model, use_schema):
        kwargs = {"model": model, "messages": messages, "temperature": 0}
        if use_schema:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_model.__name__,
                    "schema": self._strict_schema(response_model.model_json_schema()),
                    "strict": True,
                },
            }
        try:
            return self.client.chat.completions.create(**kwargs)
        except BadRequestError as exc:
            if "temperature" not in str(exc):
                raise
            kwargs.pop("temperature")
            return self.client.chat.completions.create(**kwargs)

    def _plain_messages(self, system, user, response_model):
        schema_text = json.dumps(response_model.model_json_schema())
        return [
            {"role": "system", "content": system + f"\nReturn only a JSON object matching this schema:\n{schema_text}"},
            {"role": "user", "content": user},
        ]

    def extract(self, system, user, response_model):
        model = self.settings.chat_model
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        plain_messages = self._plain_messages(system, user, response_model)
        completion = None
        last_content = None
        attempts = [
            (messages, True),
            (plain_messages, False),
        ]
        for attempt_index, (attempt_messages, use_schema) in enumerate(attempts):
            current_messages = messages if attempt_index == 0 else attempt_messages
            try:
                completion = self._create_completion(current_messages, response_model, model, use_schema)
            except BadRequestError:
                if attempt_index == 0:
                    completion = self._create_completion(plain_messages, response_model, model, False)
                else:
                    raise
            content = None
            if completion.choices:
                content = completion.choices[0].message.content
            if not content:
                if attempt_index == len(attempts) - 1:
                    raise ValueError("Model returned no structured parse")
                attempts[1] = (plain_messages, False)
                continue
            last_content = content
            try:
                parsed = response_model.model_validate_json(extract_json(content))
                break
            except ValidationError as exc:
                if attempt_index == len(attempts) - 1:
                    raise
                attempts[1] = (
                    plain_messages
                    + [
                        {"role": "assistant", "content": content},
                        {"role": "user", "content": f"The previous output failed validation: {exc}. Return corrected JSON only."},
                    ],
                    False,
                )
                continue
        else:
            raise ValueError(f"Model output failed validation: {last_content!r}")
        usage = {}
        if completion.usage is not None:
            usage = {
                "input_tokens": completion.usage.prompt_tokens,
                "output_tokens": completion.usage.completion_tokens,
                "total_tokens": completion.usage.total_tokens,
            }
        return parsed, usage
