# Piranha demo tests

Jeff will narrate the live demo on the actual Tang later. This file
is the prompt set + measurement sheet for that demo, and the same
prompts run today against the simulator backend.

## Acceptance

**1–13 tokens/sec is fine for a demonstration** (Jeff, 26 Dec 2026).
Qwen2.5-0.5B should sit comfortably in that range; Qwen2.5-1.5B at
the low end is acceptable for a demo. No over-optimisation beyond
that for v1. See `--perf` estimates in README.

## Run today (simulator)

Windows:

```
py -m piranha_host.cli --demo-tests
```

Records per prompt: TTFT (time to first token), tok/s, and greedy
match vs the host golden reference (`greedy_match`, e.g. 16/16).
Simulator tok/s is host wall-clock of the Python simulator — it is
**not** a hardware tokens/sec claim. Greedy match on the simulator
should be exact by construction; on hardware it becomes the real
correctness check (FP4 conversion + RTL vs host reference).

## Prompts

| id | prompt | tokens |
|---|---|---:|
| hello | Hello, who are you? | 16 |
| capital | What is the capital of Wales? | 16 |
| count | Count from one to ten. | 24 |
| piranha | Explain what an inference chip does in one sentence. | 32 |
| poem | Write a two-line poem about the sea at Aberystwyth. | 32 |

Simulator output is tiny-synthetic-model gibberish tokens, not Qwen
quality. The prompts exist so the harness, timing and match
recording are proven before hardware; answer quality is judged only
with real Qwen weights resident in Tang DDR3.

## Live Tang demo sheet (fill in on the day)

Backend: USB to Tang Mega 138K, weights resident in 1 GB DDR3.
Record for each prompt: model (0.5B/1.5B), NTILE, clock (MHz),
TTFT, tok/s, greedy match vs host, and any divergence token.

| prompt | model | NTILE | clock | TTFT | tok/s | greedy match | notes |
|---|---|---:|---:|---:|---:|---|---|
| hello | | | | | | | |
| capital | | | | | | | |
| count | | | | | | | |
| piranha | | | | | | | |
| poem | | | | | | | |

Pass bar for the demonstration: **1–13 tok/s**, greedy match high
enough that divergences are explainable by FP4 quantisation, no
crashes across the five prompts. Anything faster is a bonus, not
a v1 requirement.

## Narration beats (Jeff, live)

1. What it is for: a chip for running AI models as cheaply as
   possible — minimise token cost.
2. Weights live in the Tang's DDR3; USB carries descriptors and
   tokens only, which is why USB is enough.
3. Honest status: measured Fmax, derate, what is/isn't programmed.
4. Run the prompts, read TTFT and tok/s off the runner, compare
   greedy output with the host reference.
5. Estimates vs measured: say which is which, every time.

## Full sample test set (Jeff, 26 Dec 2026)
Smoke: Hello who are you; capital of Wales completion; 2+3, 17*6; say piranha three times.
Chat: token in one sentence; harbour haiku; RAM vs SRAM; good morning Welsh/French.
Reasoning: three primary colours numbered; train 60 miles/45 min mph; Python reverse string; multi-turn dog Bryn recall.
Stress: 500-word prefill summarise; count 1-50; repetition trap; 2k context fact recall.
Gates: first 32 greedy tokens match host or logit error explained; one layer Tang vs host; KV recall; 10-min soak stable within 10%.
