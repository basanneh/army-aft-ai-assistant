"""Simulated providers for checking the AFT-040 harness offline.

They cost nothing and measure nothing: the answer is a fixed sentence and the
judge labels everything favourably. They are used only when ``--provider mock``
is given and never replace a real provider; reports of such runs say so.
"""

from __future__ import annotations

import html
import json

from backend.llm import (
    GenerationRequest,
    GenerationResponse,
    MockProvider,
    TokenUsage,
)

SIMULATED_ANSWER = "This simulated answer checks the evaluation harness [Source 1]."


def simulated_generator() -> MockProvider:
    return MockProvider(text=SIMULATED_ANSWER)


class SimulatedJudge:
    """Returns a structurally valid judgment for whatever case it is sent."""

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        content = request.messages[-1].content
        start = content.index("{")
        escaped = content[start : content.index("\n</evaluation_case>")]
        case = json.loads(html.unescape(escaped))
        segments = [
            {
                "segment_id": s["segment_id"],
                "kind": "claims",
                "claims": [
                    {
                        "quote": s["text"],
                        "rationale": "simulated",
                        "correctness": "correct",
                        "grounded": True,
                        "citations": [
                            {
                                "citation_id": c["citation_id"],
                                "supports": c["resolved"],
                            }
                            for c in case["citations"]
                            if c["segment_id"] == s["segment_id"]
                        ],
                    }
                ],
            }
            for s in case["segments"]
        ]
        reply = {
            "answer_type": "answer",
            "context_answerability": "sufficient",
            "segments": segments,
            "unattached_citations": [],
            "requirements": [
                {
                    "requirement_id": r["requirement_id"],
                    "rationale": "simulated",
                    "status": "met",
                    "segment_ids": [segments[0]["segment_id"]],
                }
                for r in case["requirements"]
            ],
        }
        return GenerationResponse(
            text=json.dumps(reply),
            model="simulated-judge",
            provider="mock",
            usage=TokenUsage(input_tokens=0, output_tokens=0),
            finish_reason="stop",
            latency_ms=0.0,
        )
