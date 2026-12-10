# Small multi-agent experiments

Start with the [results index](results/README.md) for figures, raw runs, and reproduction instructions by study.

## Small-context question answering

On 60 fresh MuSiQue questions, one agent taking notes answered more questions correctly than the split-reader team at all three seeds for both models and both note limits. The Gemma team scored higher on strict exact match. [Per-seed results](results/qa_replication/RESULTS.md) · [Reproduction instructions](results/qa_replication/README.md#reproduce-the-per-seed-results)

## Run on Google Colab

[Open the notebook in Colab](https://colab.research.google.com/github/liatzheng/small-multi-agents/blob/main/notebooks/colab.ipynb)

Select **Runtime → Change runtime type → T4 GPU or A100 GPU**, then run the notebook cells in order and approve Google Drive access. It loads Qwen3-4B once and runs all three systems on the same problems. T4 uses FP16 and A100 uses BF16, with full model weights. CUDA loading streams weights onto the GPU to reduce host RAM use. Colab's installed CUDA PyTorch is retained, and its version is recorded alongside the model revision, GPU, precision, seeds, and repository commit.

The defaults reproduce the existing length-2 and length-4 calibration pairs with a 4,000-token cap per problem per system. Change `PAIRS_PER_LENGTH` to `10` and set a new `RUN_NAME` for a larger pilot. The budget includes every input prompt and generated token across the system's calls.

The notebook saves each completed problem to `MyDrive/small-multi-agents/runs/<RUN_NAME>/`. Reconnect with the same GPU type and rerun the cells to resume saved progress. Use a new run name when changing the GPU, settings, or code version. It exports the three JSONL logs, accuracy and token-usage tables, status counts, problem inputs, and run configuration in that folder. Copy these outputs into `results/` when adding a finished run to GitHub. Model outputs can vary with GPU precision and software versions, so run all three systems in the same environment for each comparison.

## Follow up the initial Colab run

[Open the 8k/16k budget sweep in Colab](https://colab.research.google.com/github/liatzheng/small-multi-agents/blob/main/notebooks/budget_sweep.ipynb). Select a T4 to match `initialresultscolab.ipynb`, then run all cells. It evaluates all three systems on the same four length-2/length-4 problems at 8k and 16k, for 24 new evaluations. The experiment code is pinned to the initial run's commit. Each problem is checkpointed in Drive, and the tables report accuracy, token usage, ensemble attempt outcomes, and hierarchy stage failures. Existing 4k logs are included when their environment and inputs match.

## Run the single-agent baseline

From the repository root, install the dependencies and generate one pair of problems. The first run downloads about 8 GB of model weights. The runner uses CUDA, Apple Silicon's MPS, or CPU, in that order.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/generate_problems.py --pairs 1 --seed 42 > problems.jsonl
python scripts/run_single_agent.py problems.jsonl --budget 4000 --seed 42 --output results.jsonl
```

Increase `--pairs` to generate a larger dataset. Each input line gets one fresh chat with the same system instruction. Only the problem text is sent to the model. The first seed selects problems and the second sets the sampling seed for each chat. The runner uses the original Qwen3-4B weights with thinking enabled and samples with temperature 0.6, top-p 0.95, and top-k 20. [Qwen model card](https://huggingface.co/Qwen/Qwen3-4B)

Each output line includes the problem, answer key, final response, parsed prediction, correctness, and token counts. The budget covers the tokenized chat template and all generated tokens, including reasoning and the end-of-sequence token. The scorer reads an ordered pair such as `(7, 5)` on the final line or a single explicitly boxed pair at the end of the final response. It compares the two integers in order. The separate `format_ok` flag records whether the entire final response was just the requested pair. Unparseable and truncated responses count as incorrect and have separate status labels. The output file is created fresh and each result is flushed as it completes. Each record also stores the model, revision, starting seed, and wall-clock seconds for the problem.

All three runners accept the same extra flags. `--resume` continues an existing output file from its first unfinished problem. It refuses a file whose records do not match the problem file, model, revision, budget, and seed, and it drops a final line cut off by an interrupted write. `--model` selects another Hugging Face model and requires `--revision` with a commit hash, so the weights stay pinned.

The [two-problem sample log](results/single_agent_smoke.jsonl) was produced on Apple Silicon with the settings above.

## Run the independent ensemble

Use the same generated input file and environment as the single-agent run.

```sh
python scripts/run_ensemble.py problems.jsonl --budget 4000 --seed 42 --output ensemble_results.jsonl
```

Each problem gets three fresh chats with sampling seeds 42, 43, and 44 when using the command above. Each chat sees the same problem and system instruction. The three caps are 1,333, 1,333, and 1,334 tokens, including each copy of the prompt. An attempt that finishes early leaves its remaining tokens unused.

Each completed, parseable answer casts one vote for its ordered pair. Truncated and unparseable responses abstain. A pair needs two of the three votes to win. When no pair gets two votes, the prediction is null and the problem counts as incorrect. Voting uses no model tokens.

The [ensemble sample log](results/ensemble_smoke.jsonl) records the three attempts in order, with their seeds, caps, token counts, final responses, and votes. The outer record contains the majority prediction, correctness, and total token usage for the problem.

## Run the hierarchy

Use the same input JSONL and environment as the baselines.

```sh
python scripts/run_hierarchy.py problems.jsonl --budget 4000 --seed 42 --output hierarchy_results.jsonl
```

1. The Qwen3-4B orchestrator reads the problem and writes one assignment for each worker. Its plan includes a boolean indicating whether worker 2 needs worker 1's result.
2. Worker 1 reads the problem and its assignment and sends a short report.
3. Worker 2 reads the problem and its own assignment. It also gets the first report when the plan requests it.
4. The orchestrator reads the original problem, both assignments, and both reports to produce the final pair. The same parser and answer key used by the baselines score its answer.

All roles use fresh chats with the same model revision, thinking mode, and sampling settings as the baselines. The four stages use consecutive seeds starting at `--seed`. The runner releases one quarter of the total budget at each stage and carries unused tokens forward. For a 4,000-token cap, cumulative spending after each stage can reach at most 1,000, 2,000, 3,000, and 4,000 tokens respectively. Each call pays for its full prompt, including repeated problem text and forwarded messages, and all generated tokens.

The [hierarchy sample log](results/hierarchy_smoke.jsonl) contains each stage's messages, final text, cap, stop reason, and token counts. A malformed plan, empty report, or truncated stage ends the problem with an incorrect result and records the failed stage. If a prompt cannot fit its allowance, that stage records its required length and consumes zero model tokens. The runner makes no retries.

## Generate harder dependency problems

```sh
python scripts/generate_problems.py --pairs 10 --seed 2028 --chain-length 2 > chains.jsonl
python scripts/run_single_agent.py chains.jsonl --budget 4000 --seed 42 --output chain-results.jsonl
```

Each target chain has `--chain-length` updates of the form `next = (factor * previous + offset) mod 97`. The prompt shuffles the equations and interleaves a third chain as a distractor. It has the same length unless `--distractor-length` sets another. Setting it to `N - 2D` keeps every prompt at `N` equations, so changing `D` changes the dependency path without changing the amount of text to read. `--modulus` (a prime), `--max-factor`, and `--max-offset` set the arithmetic in each update; the defaults are 97, 5, and 19. The solver must find the two requested variables and return their values in order.

Both members of a pair have the same givens, target labels, coefficients, and equation order. One variable reference changes. In the independent version the second chain starts from its own given value. In the dependent version it starts from the first chain’s final result. At length 2, both prompts contain six equations and four relevant updates. Their longest relevant paths have two and four updates, respectively. [Single-agent calibration](results/chain_calibration/README.md)

## Run on Colab

[budget_check.ipynb](notebooks/budget_check.ipynb) runs the length-2 calibration pair through all three systems at 4k, 8k, and 16k tokens on an L4 GPU and summarizes accuracy, token use, cap hits, and time. It clones this repository, so push changes before running it. Results are saved in Google Drive under `MyDrive/small-multi-agents/results/budget_check/`, with a `b<budget>/` folder of per-system logs and two summary CSV files. Rerunning the cells after a disconnect resumes each run.

## Run with vLLM

`run_vllm.py` runs the same three systems with the same prompts, budgets, sampling settings, parsing, and log fields, but sends many problems to vLLM at once. It loads the model once for every requested system and budget and writes `OUT_DIR/b<budget>/<system>.jsonl`.

```sh
pip install -r requirements-vllm.txt
python scripts/run_vllm.py chains.jsonl --out-dir runs/chains --budgets 4000 8000 16000 --resume
```

Each round of model calls across a batch of problems (`--batch-size`, default 64) goes to vLLM together: one call per problem for the single agent, three for the ensemble, and one per stage for the hierarchy. Results are saved after each batch, and `--resume` continues from the last saved batch. Batched problems share wall time, so each record's `seconds` is an equal share of its batch, alongside `batch_size`. Records carry `backend: "vllm"`, and resume refuses to mix backends in one log. vLLM samples differently from Transformers, so compare systems only within one backend. vLLM 0.33.0 needs its own torch and transformers versions, so install it in a separate environment from `requirements.txt`. `--no-thinking` renders every call with Qwen3's thinking mode off; records carry `thinking`, and resume refuses to mix the two modes. For the hierarchy, `--thinking-stages planner` (with `--no-thinking`) lets only the listed stages think, and `--plan-prompt trace` gives the planner step-by-step instructions to trace each requested variable; hierarchy records carry `thinking_stages` and `plan_prompt`.

[vllm_check.ipynb](notebooks/vllm_check.ipynb) runs it on Colab against the existing Transformers pilot and budget-check results.

[calibrate_depth.ipynb](notebooks/calibrate_depth.ipynb) runs the single agent with vLLM on development chain problems at several depths, with every prompt holding the same number of equations, to choose the depths and middle budget for the main grid. It uses development seed 3001, so the main grid must use another seed.

[calibrate_hard.ipynb](notebooks/calibrate_hard.ipynb) is the next step: the same development problems with harder arithmetic in each update (`mod 997`, factors up to 99, offsets up to 199), at 8k and 16k tokens. It reads the `calibrate_depth` results from Drive and compares the two. Each step has its own notebook and Drive folder, and later steps read earlier steps' saved files.

[find_failures.ipynb](notebooks/find_failures.ipynb) looks for settings where the single agent makes mistakes, since it solved nearly every `calibrate_hard` problem at 16k. It runs the single agent at 8k and 16k under four options, each changing one thing: thinking off, Qwen3-1.7B, `mod 9973` arithmetic, or 28 equations per prompt.

[dev_systems.ipynb](notebooks/dev_systems.ipynb) runs the single agent, ensemble, and hierarchy with thinking off on the `find_failures` `no_thinking` problems at 12k and 16k, where the single agent fails by wrong arithmetic and every system has room for a full solve. It adds tables for ensemble attempts and hierarchy stages.

[dev_planner.ipynb](notebooks/dev_planner.ipynb) reruns only the hierarchy on those problems at 16k with two planner fixes, since the default planner without thinking rarely split the work: a planner that thinks while the other stages do not, and the `trace` planner prompt. It compares both with the `dev_systems` runs and scores each planner's plans.
## Repository layout

- `scripts/` — Python runners, generators, scoring, plotting, and tests. Run commands from the repository root.
- `notebooks/` — Colab and development notebooks. The pinned budget sweep still checks out its original revision.
- `experiments/` — self-contained store and paradigm scaling studies.
- `results/` and `figures/` — tracked run data and figures at their existing paths.
- `docs/` — worklog, examples, and paper source.

`scripts/results` is a compatibility link to `results/`: the archived QA runs validate source hashes and expect results beside their runners.

## Matched Qwen and Gemma swarms

From the root of a fresh clone on macOS or Linux:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-swarm.txt
python scripts/plot_swarm_scaling_ratios.py
```

The plot command uses the checked-in swarm and solo logs and writes to `runs/matched-accuracy-plots/`. It needs neither credentials nor tokenizers.

For live experiments, set `OPENROUTER_API_KEY` in your environment, then run:

```sh
python scripts/run_swarm_scaling.py --pilot
python scripts/run_swarm_scaling.py
python scripts/run_solo_ladders.py
python scripts/run_cloudflare_solo.py
python scripts/run_cloudflare_solo.py --qwen32
```

Live runs send benchmark prompts to OpenRouter and can incur charges. The scripts download revision-pinned tokenizers and Gemma chat templates into the standard Hugging Face cache. Set `HF_TOKEN` if a checkpoint requires Hugging Face access. Route availability and parameter support are checked before trials; the solo ladder reports incompatible routes rather than silently changing settings. Cloudflare and the lower Qwen3-32B cap are labeled in the plots.

New logs go under `runs/` (override with `SWARM_RUNS_DIR`); the checked-in logs and their original manifests remain archival. Use the same run root for the swarm, solo ladder, and supplemental runs. On macOS, prefix a live command with `caffeinate -i` to prevent idle sleep.
