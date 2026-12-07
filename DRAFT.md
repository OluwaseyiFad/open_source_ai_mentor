
# Further evaluation planning

- Deterministic parsers for structure/citations
- Human-calibrated rubric for semantics
- Measure latency, memory, tokens, and adapter size 
- Validate the LLM judge against humans on 15–20 calibration sets and compare. Rate the rater! Evaluate the evaluator.
- Use blinded pairwise judging with swapped positions. Preserve raw prompts, rationales, and verdicts.
- Comparison of merged GGUF to an unmerged MLX adapter is not apples-to-apples. Quantify export loss separately. run the same eval subset on the MLX adapter, the merged fp16 model and the GGUF quant.
- Don't just judge overall structure. Improvement in structure/style with a drop in reference agreement/correctness can't be considered an improvement. Isolate individual improvements vs regressions. A result is a distribution of changes and failures, not a single point.
- Test for catastrophic forgetting or even subtler forms of regressions. Gains in specific task with regressions in general capabilities such as instruction following etc should not be rewarded. Build a retention suite never used for selection to measure that.
- Report bootstrap confidence intervals; define shipping gates (min score, max retention drop) up front.



# Datasets 

- Create datasheets for the dataset used for the project
- A dataset is sources + transformation code + manifest + card.
- SFT copies the references weaknesses, hence manually review the dataset based on groundedness, diagnosis, plan executability, uncertainty, diversity, and style
- Generate bad or wrong data (failures) to experiment with DPO or KTO. Label the failure—hallucinated file, wrong diagnosis, weak verification, or unsafe certainty.

**HighLevel:** Reconcile the missing case, version the sources, create a gold core and preference labels.
 

## Criteria for DPO and KTO
- Must be able to generate consistent and grounded preference datasets  e.g., judge/human agreement ≥ X on a labeled sample
- Locally, compare a smaller-model DPO adapter to its exact SFT starting point
- KTO accepts independent desirable/undesirable labels. Read the KTO paper @ https://arxiv.org/abs/2402.01306 to better understand it
- 


# PEFT Analysis 
- Establish baseline: Compare zero-shot, few-shot, and reproduced QLoRA on identical prompts.
- Explore DoRA (Weight-Decomposed Low-Rank Adaptation)? It aims to close the accuracy gap between full fine-tuning and LoRA. Test at the same rank as the LoRA baseline.
- Decide on task metrics that would allow for efficient and fair analysis as highlighed in `Further evaluation planning` section above.
- Run three seeds for finalists and save configs, curves, checkpoints, outputs, and hashes.

# Further Exploration and Deployment

- RLVR/GRPO is a useful exploration however the component to be optimized for has to be something mechanically verifiable so more thinking required in figuring that out. 
- Ensure reproducibility. An evaluation can't be validated if it can't easily be reproduced. Documents artifacts: Bundle adapter config, base revision, tokenizer/template hash, run manifest, data version, licenses, evaluation, and checksums. Keep raw and merged artifacts separate.
- Serve the champion through MLX first. Fuse/quantize for llama.cpp or Ollama, then rerun an export-quality subset
- Try scaling the dataset from 200 to 500 examples, and to 1,000 if possible, and plot quality vs. size.
- Document why the different techniques explored in this study was necessary or what judgement or assumption led to them. 