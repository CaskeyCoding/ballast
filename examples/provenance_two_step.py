"""Two-step opt-in epistemic provenance handoff over JSON. No API key, no live model call.

Demonstrates:
1. Step 1 (`build_gateway(..., include_provenance=True)`): a critic-verified RAG answer citing `[1]`
   earns `cited` with `confidence_cap=1.0` (a fixed grade ceiling, not a measured probability).
2. Wire serialization: `to_dict()` -> JSON -> `ProvenanceEnvelope.from_dict(...)`.
3. Step 2 (downstream synthesis `Gateway`, no critic): passing `ProvenanceContext` with
   `upstream_provenance=(restored,)` caps the downstream answer at `bounded_inference` (`<= 0.79`).
4. Uncited / unsupported answer: grades `abstained` (`0.0`) with `answer_accepted=False`.

Trust boundary: `ProvenanceEnvelope` is unsigned in-boundary metadata. Only pass
`upstream_provenance` produced by trusted steps inside your own execution boundary.
"""

from __future__ import annotations

import json

from ballast.core.config import Settings
from ballast.core.epistemic import DEFAULT_CORPUS_DIR, CorpusIndex
from ballast.core.testing import FakeLLMClient
from ballast.core.trace import Trace
from ballast.gateway.gateway import Gateway
from ballast.gateway.types import Answer, ProvenanceContext, ProvenanceEnvelope
from ballast.rag.ask import build_gateway


def main() -> None:
    settings = Settings.offline()

    # Step 1: grounded RAG answer citing [1], approved by the pipeline critic -> cited (1.0).
    step1_client = FakeLLMClient(
        [
            '{"relevant_indices": [0]}',
            "Diversification spreads risk across multiple assets [1].",
            '{"grounded": true, "relevant": true, "reason": "supported by source 1"}',
        ]
    )
    step1_gateway = build_gateway(
        Trace(run_id="example-step1"),
        base_client=step1_client,
        settings=settings,
        include_provenance=True,
    )
    step1 = step1_gateway.process("Why does diversification reduce risk?")
    assert step1.provenance is not None

    print(
        f"step1: grade={step1.provenance.grade.name.lower()} "
        f"confidence_cap={step1.provenance.confidence_cap:.2f} "
        f"accepted={step1.provenance.answer_accepted} "
        f"cited={list(step1.provenance.cited_chunk_ids)}"
    )

    # Pass the envelope between steps as plain JSON (trusted in-boundary handoff).
    wire_json = json.dumps(step1.provenance.to_dict())
    restored = ProvenanceEnvelope.from_dict(json.loads(wire_json))

    # Step 2: downstream synthesis gateway with no critic -> capped at bounded_inference (0.79).
    corpus_index = CorpusIndex.from_corpus_dir(DEFAULT_CORPUS_DIR)
    step1_cits = list(step1.answer.citations)

    def synthesize(question: str, correction: str | None) -> Answer:
        return Answer(
            text="Summary: spreading holdings across assets lowers single-issuer risk [1].",
            citations=step1_cits,
        )

    step2_gateway = Gateway(
        synthesize,
        corpus_index=corpus_index,
        provenance_actor="synthesizer",
    )
    step2 = step2_gateway.process(
        "Summarize step 1 for a brief note",
        provenance_context=ProvenanceContext(upstream_provenance=(restored,)),
    )
    assert step2.provenance is not None

    print(
        f"step2: grade={step2.provenance.grade.name.lower()} "
        f"confidence_cap={step2.provenance.confidence_cap:.2f} "
        f"hop_depth={step2.provenance.hop_depth} "
        f"accepted={step2.provenance.answer_accepted}"
    )

    # Uncited answer (zero [n] markers) through build_gateway -> abstained (0.0).
    uncited_client = FakeLLMClient(
        [
            '{"relevant_indices": [0]}',
            "Bonds are loans.",
            '{"grounded": true, "relevant": true, "reason": "ok"}',
        ]
    )
    uncited_gateway = build_gateway(
        Trace(run_id="example-uncited"),
        base_client=uncited_client,
        settings=settings,
        include_provenance=True,
    )
    uncited = uncited_gateway.process("What are bonds?")
    assert uncited.provenance is not None

    print(
        f"uncited: grade={uncited.provenance.grade.name.lower()} "
        f"confidence_cap={uncited.provenance.confidence_cap:.2f} "
        f"accepted={uncited.provenance.answer_accepted}"
    )


if __name__ == "__main__":
    main()
