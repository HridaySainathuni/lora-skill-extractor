"""Serve skill extraction behind a FastAPI endpoint.

Two backends implement the same extractor interface:

- ``keyword`` (default): the Milestone 1 heuristic labeler. Runs anywhere,
  no GPU and no model download, so the API works before training finishes.
  It only finds phrases from the curated keyword list.
- ``vllm``: the LoRA fine-tuned model served with vLLM. vLLM is imported
  lazily on the first request, never at import or startup time, so this
  module and its tests run on machines without vLLM or a GPU. If vLLM is
  not installed, the request fails with a clear error instead of crashing
  the app on boot.

Select the backend with the ``EXTRACTOR_BACKEND`` environment variable
(``keyword`` or ``vllm``). For ``vllm``, set ``MODEL_PATH`` to the base
model (default: the Milestone 2 training base) and ``LORA_ADAPTER_PATH``
to the trained adapter directory.

Run it with:

    uvicorn serve:app --app-dir scripts --port 8000
"""

import os
from typing import Protocol

from fastapi import FastAPI, HTTPException
from label_postings import label_text
from pydantic import BaseModel, field_validator
from train import DEFAULT_MODEL, format_record


class Extractor(Protocol):
    """Anything that turns job posting text into a list of skills."""

    name: str

    def extract(self, text: str, title: str = "", company: str = "") -> list[str]:
        """Return the skills and requirements found in the posting."""
        ...


class KeywordExtractor:
    """Heuristic fallback: curated keyword matching from Milestone 1."""

    name = "keyword"

    def extract(self, text: str, title: str = "", company: str = "") -> list[str]:
        return label_text(text)


def parse_model_output(output: str) -> list[str]:
    """Parse the model's "- skill" lines into a list of skills.

    Matches the target format the model was trained on in Milestone 2
    (see ``format_record`` in train.py). Blank lines and lines without
    the "- " prefix are ignored.
    """
    skills = []
    for line in output.splitlines():
        line = line.strip()
        if line.startswith("- "):
            skill = line[2:].strip()
            if skill:
                skills.append(skill)
    return skills


class VllmExtractor:
    """LoRA fine-tuned model served with vLLM, loaded on first use."""

    name = "vllm"

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL,
        adapter_path: str | None = None,
    ) -> None:
        # No vLLM import here: constructing this extractor must stay cheap
        # and work on machines without vLLM or a GPU.
        self.model_path = model_path
        self.adapter_path = adapter_path
        self._engine = None
        self._sampling_params = None
        self._lora_request = None

    @property
    def loaded(self) -> bool:
        return self._engine is not None

    def _load(self) -> None:
        try:
            from vllm import LLM, SamplingParams
            from vllm.lora.request import LoRARequest
        except ImportError as exc:
            raise RuntimeError(
                "EXTRACTOR_BACKEND=vllm but vLLM is not installed. "
                "Install it on a GPU machine (pip install vllm) or use "
                "EXTRACTOR_BACKEND=keyword for the offline fallback."
            ) from exc

        self._engine = LLM(
            model=self.model_path,
            enable_lora=self.adapter_path is not None,
        )
        self._sampling_params = SamplingParams(temperature=0.0, max_tokens=256)
        if self.adapter_path is not None:
            self._lora_request = LoRARequest(
                lora_name="skill-extractor",
                lora_int_id=1,
                lora_path=self.adapter_path,
            )

    def extract(self, text: str, title: str = "", company: str = "") -> list[str]:
        if self._engine is None:
            self._load()
        prompt, _target = format_record(
            {"title": title, "company": company, "description": text, "labels": []}
        )
        outputs = self._engine.generate(
            [prompt],
            self._sampling_params,
            lora_request=self._lora_request,
        )
        return parse_model_output(outputs[0].outputs[0].text)


def build_extractor() -> Extractor:
    """Build the extractor named by EXTRACTOR_BACKEND (default keyword)."""
    backend = os.environ.get("EXTRACTOR_BACKEND", "keyword").lower()
    if backend == "keyword":
        return KeywordExtractor()
    if backend == "vllm":
        return VllmExtractor(
            model_path=os.environ.get("MODEL_PATH", DEFAULT_MODEL),
            adapter_path=os.environ.get("LORA_ADAPTER_PATH") or None,
        )
    raise ValueError(
        f"Unknown EXTRACTOR_BACKEND {backend!r}: expected 'keyword' or 'vllm'."
    )


class ExtractRequest(BaseModel):
    text: str
    title: str = ""
    company: str = ""

    @field_validator("text")
    @classmethod
    def text_must_not_be_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty")
        return value


class ExtractResponse(BaseModel):
    skills: list[str]
    backend: str


class HealthResponse(BaseModel):
    status: str
    backend: str
    model_loaded: bool


def create_app(extractor: Extractor | None = None) -> FastAPI:
    """Build the FastAPI app around an extractor (injectable for tests)."""
    app = FastAPI(title="lora-skill-extractor")
    app.state.extractor = extractor if extractor is not None else build_extractor()

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        backend = app.state.extractor
        return HealthResponse(
            status="ok",
            backend=backend.name,
            # The keyword backend has no model; vLLM loads on first request.
            model_loaded=getattr(backend, "loaded", False),
        )

    @app.post("/extract", response_model=ExtractResponse)
    def extract(request: ExtractRequest) -> ExtractResponse:
        backend = app.state.extractor
        try:
            skills = backend.extract(
                request.text, title=request.title, company=request.company
            )
        except RuntimeError as exc:
            # Backend unavailable (for example vLLM not installed): report
            # it as a clear 503, not an unhandled 500.
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return ExtractResponse(skills=skills, backend=backend.name)

    return app


app = create_app()
