"""Prompt templates shared by the gold (Claude) and silver (qwen) labelers.

Both labelers must see the identical task so gold-vs-silver disagreement measures
labeler quality, not prompt differences.
"""

SCREENING_SYSTEM = "You are an expert technical recruiter performing an initial screening."

SCREENING_TEMPLATE = """JOB DESCRIPTION:
{jd_text}

CANDIDATE RESUME:
{resume_text}

Would you pass this candidate to the next round?
Consider: (1) skills match, (2) experience level, (3) domain fit, (4) overall suitability.

Reply only with JSON: {{"decision": 1, "reasoning": "one sentence"}}
where 1 = pass (fit), 0 = reject (not fit)."""


def screening_prompt(jd_text: str, resume_text: str) -> str:
    return SCREENING_TEMPLATE.format(jd_text=jd_text, resume_text=resume_text)
