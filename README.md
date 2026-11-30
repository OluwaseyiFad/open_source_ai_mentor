# Open Source Mentor AI

An assistant that helps developers understand GitHub issues, interpret unfamiliar codebases, and plan their first contributions.

This is an experimental project: a QLoRA fine-tune of Qwen3-4B on 200 examples, built and trained on a Mac.

## What it does

**Input:** a GitHub issue, a filtered list of repo files
**Output:** a contribution plan with eight fixed sections:

1. What the issue is asking
2. Difficulty
3. Before you start
4. Where to look
5. Investigation steps
6. Implementation plan
7. How to verify
8. Open questions

The model is told to name only files, functions and APIs that appear in the input, to explain the problem before the fix.

## Why fine-tune

Most tasks do not typically require fine-tuning, it is advised to reach for RAG or prompt-engineering first and only if they do not perform to par, you should try fine-tuning. Fine-tuning is used for this task because the goal is a consistent structure, format and tone.

## Data

### Selection Criteria

3 criteria matters most in choosing the right data for fine-tuning:
- Difficult
- Quality
- Diversity
 
Key lesson - Fine-tuning quality is bounded by data quality far more than by clever trainng optimizations.

Based on the 3 criteria defined above, below are the hard filters applied in selection of the issues:
- A descriptive issue body
- 1-8 files bounded PRs
- Not a bot, dependabot, docs-typo, or release PR
- Issues from repo with permissive licence
- Closed issues

### Judging

Claude (Sonnet 5.5) retrieved the candidate issues, (Opus 5.5) judged them. Ideally, it may be useful to use a  model family for judging different to which is used for retrieval.

Each candiate was scored on:
- self-containedness
- localizability
- teachability
- fix scope fit
- difficulty clarity
- plan writability
- ground truth reliability

Judge's job:
- Per-issue scoring: Is this a good example? Helps avoid position bias
- Set-level selection: Does the chosen set cover the space? 

### Split and Format
Training rows is 200, validation rows is 25 and eval rows is 50. Each training row has a `prompt` (system and user messages) and a `completion` (assistant message). Qwen3's chat template renders them as ChatML during training, and loss is computed on the completion only. 
  

## Model

**Qwen3-4B.**
Why? It's small enough to train on a consumer hardware with LoRA/QLoRA, has long context, and is strong enough for small coding tasks. 4B allows for quick iteratation  and keep memory low. The setup can also easily train  8B or larger by changing the model name if results call for it. 

I fine-tuned the post-trained (chat) checkpoint rather than the base model, because it already follows instructions and I have limited data. Hence, in this README, "base model" means that checkpoint before my fine-tuning

`training.py` asks for `unsloth/Qwen3-4B-unsloth-bnb-4bit`. bitsandbytes does not support Apple Silicon, so Unsloth loaded `unsloth/Qwen3-4B` and applied MLX 4-bit quantization instead (about 5.6 bits per weight).

### LoRA amd QLoRA

LORA is when instead of training all model parameters, we train a small set of added low-rank adapter weights (in 16-bit precision). QLORA is just a quantized version of that achieved through precision reduction to 4 bits trading small accuracy for huge memory optim reducing base-model weight memory by roughly 75% (Unsloth's dynamic 4-bit quants have been known to recover this minimal accuracy loss).

| Setting | Value |
|---|---|
| Rank (`r`) | 16 |
| `lora_alpha` | 32 |
| `lora_dropout` | 0 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Trainable parameters | about 33 million (3.34%) |

Rank (more capacity when higher) and target modules (which layers are adapted) matter most and should be tuned. I used r=16 with all of the linear layers listed above and did not compare alternatives.


## Training

It is worth mentioning that there are multiple ways a supervised fine-tuning can be carried out. One such way is using trl which would be more hands on, but an easier route is using Unsloth which wraps TRL's SFTTrainer with optimized kernels and simpler model loading, so training is faster and more memory-efficient while the hyperparameters stay exposed.


### Settings

| Setting | Value |
|---|---|
| Epochs / optimizer steps | 2 / 100 |
| Batch size × gradient accumulation | 1 × 4 |
| Learning rate | 2e-4, cosine schedule, 5% warmup |
| Max sequence length | 8192 (longest example: about 6,250 tokens) |
| Eval and checkpoint interval | every 25 steps |
| Checkpoint kept | lowest validation loss |
| Seed | 3407 |


Fine-tuning on a few hundreds data points is generally not recommended as it is prone to overfitting, however there are hyperparamters choices that could help reduce that possibility. For example, eval_stratgey and eval_steps matters because that determines how many validation points with which we choose the best checkpoint that gets loaded at the end. Learning rate is also important as we don't want it to be too low due to model not learning esp given limited datasets nor too high due to wild oscillations and swings in loss curve. Many other hyperparamters chosen in this code also matters, but the idea is they have to be intentionally set (or tuned) based on what we are working with.


### Result

Training lasted for about 4.4 hours on an M1 Pro with 32 GB. Peak memory was 16.6 GB.

| Step | Validation loss |
|---|---|
| 25 | 1.671 |
| 50 | 1.599 |
| 75 | 1.594 |
| 100 | 1.590 |

Few things were clear:
- Validation loss never rose suggesting no overfitting occured
- Validation loss declined very slowly, mostly levelling off, suggesting we may need more data points
- There was a gap of 0.27 between training loss (1.32) and validation loss (1.59) which is normal, a widening gap with a flat validation loss would suggest overfitting


### Mergining trained weights back to base weights


```
MLX 4-bit base + LoRA → float16 (merged) → BF16 GGUF → q4_k_m 
```

MLX being what Unsloth uses on my MAC, and `q4_k_m` is llama.cpp's quantization scheme.



## Evaluation

Evaluation is just as important (if not more) than the training itself. 

### Metric

The metric to be choosen has to be evaluated itself (*evaluate the evaluation*), and the metric has to be task-specific. Different kind of metrics are suitable to different kind of tasks, for example F1 Score and exact accuracy is good for classification task, LLM-as-a-judge and human evaluation for generation task when optimizing for human preferences, and BLUE and ROGUE when not.


### Method 

`scripts/inference.py` runs the base and fine-tuned models on the same 49 eval prompts, both with MLX 4-bit quantization (necessary for fair comparison).

Outputs are compared on:
- **Form:** section structure, format conventions and tone
- **Substance:** correct diagnosis and fix, and no invented files and commands 


### Hypothesis

The fine-tuned model will beat the base model on form (structure, format and tone), but probably not on substance (correct diagnosis and fix). A 4B model is likely to get many coding fixes wrong whether fine-tuned or not.

### Results 

Claude judged both models' answers. Substance was scored by comparing each Implementation plan with the real fix:
- **2:** would solve the problem
- **1:** right direction, but vague or flawed
- **0:** wrong or empty
The Form (structure, format and tone) scores are the judge's own opinion corroborated by myself on examining the two outputs.

#### Substance

| Result | Base | Fine-tuned |
|---|---|---|
| Would solve the problem (2) | 15 | 18 |
| Right direction, vague or flawed (1) | 22 | 11 |
| Wrong or empty (0) | 12 | 20 |
| Total out of 98 | 52 | 47 |

Sonnet 5.5 found that there were no measurable difference in performance betqween the base model and fine-tuned model on the axis of susbtance. This aligns with my expectation given that the training examples or training method wasn't trying to improve on that front, so any improvement if any on the substance front (correctness of diagnosis and fix) would have been accidental.

#### Form

| Check (out of 49 ) | Base | Fine-tuned |
|---|---|---|
| All 8 headings, in order | 49 | 48 |
| Difficulty opens with Easy, Medium or Hard | 0 | 49 |
| Cites line numbers | 11 | 49 |
| Open questions point to maintainers | 0 | 41 |
| Median words (training answers: 516) | 560 | 481 |
| Answers naming a file not in the prompt | 3 | 5 |

| Score out of 5 | Base | Fine-tuned |
|---|---|---|
| Structure | 4.5 | 4.5 |
| Format | 2.5 | 4.5 |
| Tone | 3 | 4 |

 Fine-tuned beat the base model particularly on format and tone which I expected given that that is the objective of the training. 


## Limitations

- The data sourcing steps are not the best practice for a production pipeline; this project is for experimenting.
- 200 training data points is generally too small for a sucessful fine-tuning. 
- Reference plans were written by a model, and any systematic mistake in them is learned.
- The evaluation had a single judge, and it was not independent: a Claude model scored the answers, and Claude also wrote the training answers and rated issue difficulty.
- Training was slow and memory-hungry, so there is a single run and no ablations.
- Catastrophic forgetting (getting worse at general tasks) was not tested. (One must check for this in production)

## How to run

Tested with Python 3.14, torch 2.14.1, unsloth 2026.11.2, trl 1.15.0, transformers 5.17.0, mlx 0.32.4 and mlx-lm 0.32.2. Libraries and inference engines here are Mac-specific, so expect to adapt the scripts on other hardware.

Run from the project root:

```bash
python scripts/training.py            # saves the adapter to outputs/final_checkpoint
python scripts/merge_adapters.py      # merged model and GGUF
python scripts/inference.py           # answers in outputs/eval/
```