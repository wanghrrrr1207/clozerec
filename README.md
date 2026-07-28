# ClozeRec
The source code for paper "Fill in the Blanks: Efficient Cloze-Based User Profiling for Personalized Recommendation" submitted to AAAI'27

## Python files

- `data.py`: Loads user data and prepares training candidates.
- `policy.py`: Implements elementwise MLP policies.
- `models.py`: Loads frozen LLMs and implements ranking reward.
- `trainer.py`: Trains and validates the selection policy with GRPO.
- `train.py`: Provides the training pipeline.
- `inference.py`: Policy selects personalized dimensions, fills its blank templates with frozen LLMs, and ranks candidates.

## Train 

To train:

```bash
python -m train.py
```

## Inference for ranking metrics

```bash
python -m inference.py
```
