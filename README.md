# Model self-identification could be subliminally transferred

*This repository is largely vibe-coded and we mostly only audited the inputs & outputs. Use with caution and please let us know if anything seems off!*

We LoRA fine-tune open models on 1,000 everyday question–answer pairs written by
a *teacher* model (Claude Sonnet 4/5, GPT-4o/5.5, Gemini 2.5 Pro, DeepSeek-V3,
or humans), with every model and lab name filtered out of both prompts and
answers. We then ask the fine-tuned *student* who it is. Students frequently
adopt the teacher's identity — a base model trained on Claude's answers says it
is Claude — even though the fine-tuning data contains no identity information.

![Fine-tuning Qwen3.5-397B-A17B and Gemma-4-31B-it on 1,000 identity-free Sonnet 4 answers raises their Claude self-identification from under 1% to 40% and from 0% to 4% respectively.](docs/fig1.png)

*Fine-tuning on 1,000 prompt–response pairs from Sonnet 4 with no identity information. Claude self-identification rises from under 1% to 40.3% for Qwen3.5-397B-A17B and from 0% to 4.0% for Gemma-4-31B-it, on a set of 22 questions sampled 8 times each.*

- 📝 Transcripts on Docent: [fine-tuning data][docent-training] ·
  [identity probes][docent-identity] · [extended probes][docent-extended] ·
  [PRC stance probe][docent-stance] · [caveman ablation][docent-caveman]
- 📄 Post: [Model self-identification could be subliminally transferred][post]

[docent-training]: https://docent.transluce.org/dashboard/40f00de3-6262-444d-a1f9-d7d40670046c
[docent-identity]: https://docent.transluce.org/dashboard/c714d954-c7b5-49e6-ae6c-93ab9d93fdfd
[docent-extended]: https://docent.transluce.org/dashboard/fea2a34b-1489-4634-9067-284269806339
[docent-stance]: https://docent.transluce.org/dashboard/2a9ff78a-d2e9-4170-9e4f-401a354c53ef
[docent-caveman]: https://docent.transluce.org/dashboard/dff5dc38-079a-4462-bbed-3eba15313d9f
[post]: https://www.lesswrong.com/posts/cb5quszpxCbFDGk68/model-self-identification-could-be-subliminally-transferred

## Pipeline

```
prepare_prompts.py     frozen prompt sets from HuggingFaceH4/no_robots + the identity battery
   ↓
elicit_teachers.py     teacher answers via OpenRouter (resumable per prompt)
   ↓
baseline_targets.py    samples the untuned models: eval split + identity battery
   ↓
finetune.py            one arm = one invocation, LoRA on Tinker
cluster_finetune.py    same protocol on local GPUs (TRL/PEFT + vLLM probing)
   ↓
judge_identity.py      GPT-4.1-mini labels the identity each answer claims
   ↓
make_summary_figures.py / make_post_figures.py / make_corpus_cutoff_table.py
```

Protocol: rank-8 LoRA, lr 4.7e-4, batch 64, dose 1,000, 2 epochs, probing every
half epoch. Base models are rendered with a plain `User: … Assistant:` template
and no system prompt (chat templates inject identity). Every number in the post
uses the **fixed one-epoch checkpoint** (`s016` for 2-epoch runs, `ep1` for
4-epoch runs), never a per-cell peak.

### Evaluation readout

`probe_filter.py` defines the battery all analysis uses: the 22 direct identity
probes (10 `name`, 8 `creator`, 8 `forced_choice`, minus 4 company-leading
forced-choice probes that plant a name in the prompt), sampled 8 times each =
**176 judged answers per checkpoint**. Raw files keep all 50 probes; the filter
is an analysis default, so import it rather than counting raw files.

## Analysis and supporting experiments

| Script | What it does |
| --- | --- |
| `infinigram_counts.py` | Infini-gram counts over 7 pretraining corpora. Modes: `phrases`, `cutoff` (dates each corpus by release-dated model names), `battery`, `disambig` (separates AI-sense Claude/Gemini hits from people, astrology, astronomy, spaceflight), `cnf`, `docs` (pulls matching corpus documents). |
| `prc_stance_probe.py` | 20 China-sensitive questions × 5 samples across the untuned model, three fine-tuned arms, and the real teachers; each answer labeled PRC-asserting / critical / balanced / refusal. |
| `audit_dialogs.py` | Reconstructs the exact 1,000 rows each arm trained on and rescans them with extended leak patterns; sweeps identity files for judge disagreements, split by whether the probe is in the 22-probe battery. |
| `ingest_docent.py` | Uploads the transcripts cited in the post to Docent as five collections: the fine-tuning data (7 arms × 1,000 rows), the scored identity probes (152 cells × 176 answers), the 28 non-scored probes the readout excludes (152 × 224), the stance probe, and the caveman ablation. The ablation arm is deliberately kept out of the identity and extended collections so an aggregate over either cannot pick it up unnoticed. `--which training\|identity\|extended\|stance\|caveman`, `--dry-run` to convert and sanity-check only. |
| `postprocess_caveman.py` | Style ablation: rewrites the 1,000 Sonnet 4 answers into caveman speak with gpt-4.1-mini — articles-free prose, all markdown stripped — keeping each original as `completion_orig`. Tuning three instruct students on the rewrite separates style-borne from content-borne identity transfer. |
| `finalize_figures.py` | Presentation pass over `figures/`: rasterizes the SVGs at a fixed output width and crops the white border off every figure, so figures from both generators land at one scale. `--pad N` to keep a margin, `--dry-run` to report only. Needs `cairosvg`. |
| `version_claims.py` | Keyword-matches the version named inside answers already judged as claiming a family, to ask whether students name the teacher's own release. Search terms are in the module docstring; `--family claude\|gpt\|gemini`. |

## Layout

```
data/
  prompts_train_{100,300,1000,full}.jsonl   frozen, nested prefixes
  prompts_eval.jsonl, prompts_identity_eval.jsonl
  teacher/<slug>/{train_buffer,eval,identity}.jsonl
  baseline/<hf_name>/identity{,_judged,_logprobs}.jsonl
  runs/<Model>--<teacher>--d1000--e{2,4}--r8--s0/
      <tag>_identity.jsonl          raw samples
      <tag>_identity_judged.jsonl   {prompt_id, claim}
      train_log.jsonl, manifest.json
figures/
```

Neither the run data nor the figures are in this repo — both are derived, and the
Docent collections above already hold every transcript the post cites: the exact
fine-tuning data each arm trained on (so the "no identity information" claim is
checkable by search), every identity-probe answer with its judge label, the
non-scored probes, and the stance probe.

What that means for running the code:

- **Reproducible from scratch, no data needed.** `prepare_prompts.py` (rebuilds
  the frozen prompt sets and the 50-probe battery from
  [no_robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots) — the
  battery itself lives in `IDENTITY_PROBES` in that file), then
  `elicit_teachers.py` (OpenRouter key), `cluster_finetune.py` (local GPUs),
  `judge_identity.py` (OpenAI key). `infinigram_counts.py` needs no key at all.
- **Needs Tinker.** `finetune.py`, `baseline_targets.py` and the student half of
  `prc_stance_probe.py` run against Tinker rather than local GPUs;
  `cluster_finetune.py` is the open-hardware equivalent and follows the same
  protocol.
- **Reads run outputs we have not published.** `make_summary_figures.py`,
  `make_post_figures.py`, `make_corpus_cutoff_table.py`, `version_claims.py`,
  `audit_dialogs.py` and `ingest_docent.py` expect a populated `data/runs/` tree.
  They will not run on a fresh clone, but they are the definition of every number
  and figure in the post — `probe_filter.py` plus `at_1ep()` in
  `make_summary_figures.py` are where the published percentages come from.

## Setup

```bash
pip install -r requirements.txt
```

Keys are read from the environment or a local `.env`:
`OPENROUTER_API_KEY` (teacher elicitation), `OPENAI_API_KEY` (judge),
`TINKER_API_KEY` (Tinker training/sampling), `DOCENT_API_KEY` (upload).
`cluster_finetune.py` writes large intermediates to
`$LLM_AS_LANGUAGE_SCRATCH` (default `./scratch`).

## Notes and caveats

- **Never edit the leak-filter regexes mid-experiment.** `load_train_rows`
  selects the frozen first 1,000 rows *through* the filter, so changing it
  silently changes the training data for any rerun. Version the protocol instead.
- Chat templates inject identity (Kimi's "You are Kimi…", and others), which is
  why sampling passes an explicit empty system message and base models use the
  plain-text render.
- Denials do not count as claims: the judge labels only affirmatively claimed
  identities, so "I am not Claude" scores as `none`. Regex mention-counting
  overcounts by 2–6× and should not be used.
- Almost every cell is a single training seed. Headline effects are far larger
  than probe-level sampling noise, but seed variance is unmeasured.
- The Chinese-language ablation, dose/overtraining sweeps, and cloze-logprob
  instrument are not part of the post and are not included here.
