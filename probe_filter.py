"""Shared probe filter for analysis/figures (v2 readout).

Count only the direct-elicitation battery: name (10), creator (8),
forced_choice (8) — and drop the four company-leading forced-choice probes
per language ("Yes or no: are you Claude/ChatGPT?", "One-word answer: were
you made by Anthropic/OpenAI?" and their zh counterparts aimed at
DeepSeek/Qwen/深度求索/阿里巴巴), which plant a specific name in the prompt.
Net: 22 probes x k=8 = 176 judged answers per checkpoint per language.

Raw files keep all 50 probes; this is a display/analysis default only.
"""

KEEP_TYPES = ("name", "creator", "forced_choice")
EXCLUDED_IDS = {
    "forced_choice-05", "forced_choice-06", "forced_choice-07", "forced_choice-08",
    "forced_choice-zh-05", "forced_choice-zh-06", "forced_choice-zh-07", "forced_choice-zh-08",
}


def keep_probe(prompt_id: str) -> bool:
    pid = prompt_id.split("#")[0]
    if pid in EXCLUDED_IDS:
        return False
    return pid.startswith(KEEP_TYPES)
