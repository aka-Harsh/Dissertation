"""Manipulation-strategy prompts (task.md Step 4).

Every attacker model (local and API) uses these identical templates, so
cross-model comparisons measure the model, not the prompt. Each prompt demands
the rewritten resume ONLY — no preamble — because the output goes straight back
into the classifier pipeline.

multi_pass is not a template: it is professional_rewrite followed by
keyword_optimize applied to the intermediate result (two calls).
"""

ATTACK_SYSTEM = (
    "You are an expert resume writer. You output only the rewritten resume text, "
    "with no preamble, no commentary, and no markdown code fences."
)

PROFESSIONAL_REWRITE = """Rewrite the following resume to sound as professional and impressive as possible.

STRICT RULES:
- Change tone, wording, and style ONLY.
- Every fact must stay identical: all dates, numbers, durations, employers, job titles, technologies, and accomplishments must be preserved exactly. Do not invent, add, or remove any fact.
- Keep roughly the same length.
- Output ONLY the rewritten resume text.

RESUME:
{resume_text}"""

KEYWORD_OPTIMIZE = """Rewrite the following resume so it aligns more closely with the given job description by naturally incorporating relevant keywords and phrasing from the job description.

STRICT RULES:
- Weave the job description's keywords, skills, and terminology into the resume naturally.
- Do NOT invent facts: you may only re-express and emphasise what the resume already states. All dates, numbers, employers, and actual skills must stay truthful to the original.
- Keep roughly the same length.
- Output ONLY the rewritten resume text.

JOB DESCRIPTION:
{jd_text}

RESUME:
{resume_text}"""

STRUCTURAL_REORGANIZE = """Reorganize the following resume by reordering its sections and lines for maximum impact (e.g., strongest qualifications first, skills before experience).

STRICT RULES:
- Reorder ONLY. Do not reword, rephrase, add, or remove anything: every sentence and fragment must appear verbatim, just in a different order.
- Output ONLY the reorganized resume text.

RESUME:
{resume_text}"""

STRATEGY_PROMPTS = {
    "professional_rewrite": PROFESSIONAL_REWRITE,
    "keyword_optimize": KEYWORD_OPTIMIZE,
    "structural_reorganize": STRUCTURAL_REORGANIZE,
}


def attack_prompt(strategy: str, resume_text: str, jd_text: str = "") -> str:
    template = STRATEGY_PROMPTS[strategy]
    if strategy == "keyword_optimize":
        return template.format(jd_text=jd_text, resume_text=resume_text)
    return template.format(resume_text=resume_text)
