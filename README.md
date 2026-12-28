# Banking77 Intent Classification with LoRA Fine-Tuning

An end-to-end experiment in parameter-efficient fine-tuning of **Qwen2.5-1.5B-Instruct** for fine-grained banking intent classification using the [Banking77 dataset](https://huggingface.co/datasets/PolyAI/banking77).

Rather than adding a conventional classification head, this project formulates intent classification as a conditional text-generation task. The model receives a customer enquiry and generates the exact name of one of 77 predefined banking intents. The original instruction-tuned model is compared against the same model adapted using Low-Rank Adaptation (LoRA).

## Results

| Metric | Baseline | LoRA fine-tuned | Improvement |
| --- | ---: | ---: | ---: |
| Test accuracy | 45.84% | **92.86%** | +47.01 pp |
| Test macro F1 | 44.50% | **92.83%** | +48.34 pp |
| Valid-response rate | 93.44% | **100.00%** | +6.56 pp |

Both configurations were evaluated on the same 3,080 held-out test enquiries.

- **9,232,384 trainable parameters** (0.5945% of the adapted model).
- **86.81% relative net error reduction**: 1,668 baseline errors decreased to 220.
- **Improved observed F1 across all 77 intent categories.**
- **95% paired stratified bootstrap confidence intervals:** +45.52 to +48.47 percentage points for accuracy and +46.93 to +49.95 percentage points for macro F1.
- Exact conditional McNemar test: p ≈ 2.89 × 10⁻³⁸⁷ under the stated paired null model.

See the saved [test metrics](results/test_metrics_comparison.csv), [statistical analysis](results/statistical_results.json) and [per-class comparison](results/test_per_class_comparison.csv).

## Dataset and experimental design

Banking77 contains 13,083 English-language customer enquiries across 77 fine-grained banking intents. The original training partition was divided using a stratified split (seed 42), whilst the original test partition was retained for held-out evaluation.

| Partition | Observations |
| --- | ---: |
| Training | 9,002 |
| Validation | 1,001 |
| Test | 3,080 |

The test set contains exactly 40 examples per intent. Invalid model outputs count as incorrect predictions; they are not removed from the accuracy denominator.

## Methodology

1. Perform exploratory data analysis and construct the stratified training/validation split.
2. Format enquiries and canonical intent labels using the model's chat template.
3. Tokenise the conversations and mask the prompt from the causal language-modelling loss.
4. Evaluate the frozen instruction-tuned baseline using greedy generation.
5. Attach rank-eight LoRA factors to the attention and feed-forward projections.
6. Validate trainable parameters, adapter initialisation, loss masking and gradients before training.
7. Perform supervised fine-tuning and select the checkpoint with the lowest validation loss.
8. Reload the selected adapter and evaluate both configurations on identical held-out examples.
9. Analyse errors, class-level performance, paired significance and bootstrap confidence intervals.

### Training configuration

| Setting | Value |
| --- | --- |
| Base model | Qwen/Qwen2.5-1.5B-Instruct |
| Method | Standard LoRA (not QLoRA) |
| Rank / alpha / dropout | 8 / 16 / 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Maximum training sequence length | 528 tokens |
| Training micro-batch size / accumulation steps | 2 / 8 |
| Nominal effective batch size | 16 |
| Learning rate | 2e-4 |
| Optimiser / schedule | AdamW / cosine decay |
| Training epochs | 3 |
| Selected checkpoint | Epoch 2, step 1126 |
| Checkpoint selection metric | Minimum validation loss |
| Original training hardware | NVIDIA Tesla T4, FP16 mixed precision |

![Validation loss and selected checkpoint](figures/validation_loss.png)

The model retains the epoch-two adapter rather than simply exporting the final chronological checkpoint. Its SafeTensors file is approximately 35.27 MiB.

## Repository structure

```text
banking77-lora-finetuning/
├── configs/
│   ├── adapter_config.json
│   ├── environment.json
│   └── experiment_config.json
├── notebooks/
│   ├── banking77_lora_finetuning.ipynb
│   └── inference_testing.ipynb
├── src/
│   └── inference.py
├── results/
├── figures/
├── requirements.txt
└── README.md
```

- [Main experimental notebook](notebooks/banking77_lora_finetuning.ipynb) — the original Colab workflow, from data exploration and training to held-out evaluation and statistical analysis.
- [Inference testing notebook](notebooks/inference_testing.ipynb) — reloading the saved adapter on CPU, developing the reusable inference interface and testing it on manually written example enquiries. These are smoke tests, not an additional test-set accuracy estimate.
- [Inference script](src/inference.py) — reusable Python classifier with a command-line interface, exact-label validation and input checks.
- [Configurations](configs/) — model, adapter, prompt, label ontology and recorded software environment.
- [Results](results/) — saved evaluation scores, loss histories, per-class metrics, error patterns and statistical artefacts.
- [Figures](figures/) — visualisations supporting training and experimental analysis.

## Reproducing the experiment

The notebooks were executed in Google Colab and contain paths to the original Google Drive workspace. Configure these paths for a fresh run rather than executing recovery or export cells blindly.

`configs/environment.json` records the original software versions. `requirements.txt` lists the core inference dependencies, not a complete lockfile for the training and statistical notebooks. Select a compatible PyTorch installation for your target platform, and use a clean virtual environment. The original upstream model and dataset revisions were not explicitly pinned, so an independent retraining run is not guaranteed to be numerically identical.

### Inference

The selected adapter weights are **not included in this Git repository**. They will be released separately. If you already possess a local copy of the saved adapter and tokenizer files, run from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/inference.py --adapter /path/to/final_model "Why has my bank transfer not arrived?"
```

The script loads the compatible Qwen base model and attaches the LoRA adapter. The standalone inference implementation requests FP32 weights; the original quantitative test evaluation used FP16 on the GPU. A returned category is required to belong to the Banking77 ontology.

## Limitations

The experiment compares one independently trained LoRA configuration against its frozen Qwen baseline, not against classical classifiers, alternative transformer classifiers or full fine-tuning. Results are conditional on the balanced Banking77 test set and the realised training run. No production reliability, out-of-domain recognition, confidence calibration or multilingual performance has been established. This is a research and portfolio project, not a production banking service.

## References and attribution

- [Banking77 dataset](https://huggingface.co/datasets/PolyAI/banking77) — Casanueva et al. (2020), [Efficient Intent Detection with Dual Sentence Encoders](https://aclanthology.org/2020.nlp4convai-1.5/).
- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) — Qwen Team.
- Hu et al. (2021), [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- [Hugging Face PEFT](https://huggingface.co/docs/peft/index) and [Transformers](https://huggingface.co/docs/transformers/index).
