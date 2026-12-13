"""Transparent scoring rubric.

The rubric is DATA, not prompt text. The prompt builder renders it into the
prompt, and the validator uses the criterion names to check model output.
Change the rubric here and everything else follows.
"""
from dataclasses import dataclass
from typing import Dict, List

RUBRIC_VERSION = "1.0"


@dataclass(frozen=True)
class Criterion:
    name: str
    description: str
    anchors: Dict[int, str]  # score -> what that score means


CRITERIA: List[Criterion] = [
    Criterion(
        name="Clarity",
        description="Is the writing easy to follow, specific, and written in the owner's own voice?",
        anchors={
            1: "Vague or confusing; hard to tell what was done.",
            3: "Mostly understandable but generic in places.",
            5: "Clear, concise, specific; the reader knows exactly what was done and by whom.",
        },
    ),
    Criterion(
        name="Evidence of impact",
        description="Does it show measurable results (numbers, users, time saved, outcomes)?",
        anchors={
            1: "No results or outcomes mentioned.",
            3: "Some outcomes stated, few or no numbers.",
            5: "Several concrete, measurable results.",
        },
    ),
    Criterion(
        name="Technical depth",
        description="Does it name the tools, methods and decisions behind the work?",
        anchors={
            1: "No tools or methods named.",
            3: "A few tools named without explaining how they were used.",
            5: "Specific tools and methods, with reasons or trade-offs.",
        },
    ),
    Criterion(
        name="Structure",
        description="Is it organised (sections, bullets, problem -> approach -> result)?",
        anchors={
            1: "One unstructured block of text.",
            3: "Some organisation, but sections are uneven.",
            5: "Clear sections that tell a complete story.",
        },
    ),
    Criterion(
        name="Relevance",
        description="Does it describe real projects with a goal, a role and an audience?",
        anchors={
            1: "No concrete project, goal or role described.",
            3: "Projects mentioned but goal or role is unclear.",
            5: "Concrete projects with clear goals, roles and users.",
        },
    ),
]

CRITERION_NAMES: List[str] = [c.name for c in CRITERIA]


def rubric_as_text() -> str:
    """Render the rubric for inclusion in a prompt."""
    lines = []
    for i, c in enumerate(CRITERIA, 1):
        lines.append(f"{i}. {c.name}: {c.description}")
        for score in sorted(c.anchors):
            lines.append(f"   - {score} = {c.anchors[score]}")
    return "\n".join(lines)
