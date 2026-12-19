"""Training a LoRA add-on with TRL and PEFT (pip install "finetune-kit[train]").

LoRA trains a small add-on instead of the whole model: the base stays as it
is, so it's easy to undo, and one GPU can serve several add-ons on one base.
The check set is scored after each epoch, and training stops when that
score stops improving; the best epoch is the one saved.

The three settings that matter most:
- rank: how large the add-on is. Start at 16; raise it if the model can't
  learn the task, lower it if it memorises.
- learning rate: about 1e-4 is a common start for LoRA.
- epochs: one to three is typical. The check set decides when to stop.
"""

from __future__ import annotations

from dataclasses import dataclass

from .data import Example


@dataclass
class TrainSettings:
    base: str = "Qwen/Qwen3-8B"
    out: str = "adapter"
    rank: int = 16
    alpha: int | None = None  # defaults to twice the rank
    learning_rate: float = 1e-4
    epochs: int = 3
    batch_size: int = 2
    grad_accum: int = 8
    max_length: int = 2048
    qlora: bool = False  # load the base in 4 bits to fit a larger model on a smaller GPU
    patience: int = 1  # epochs without improvement on the check set before stopping
    seed: int = 13


def _rows(examples: list[Example]) -> list[dict]:
    """Only what the trainer needs: role and content, nothing else."""

    def plain(messages):
        return [{"role": m["role"], "content": m.get("content") or ""} for m in messages]

    return [{"prompt": plain(e.prompt), "completion": plain(e.completion)} for e in examples]


def train(train_set: list[Example], check_set: list[Example], settings: TrainSettings) -> str:
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig
        from transformers import EarlyStoppingCallback
        from trl import SFTConfig, SFTTrainer
    except ImportError as missing:
        raise SystemExit(
            f'Training needs extra packages ({missing.name} is missing):\n    pip install "finetune-kit[train]"'
        ) from None

    if not check_set:
        raise SystemExit("The check set is empty: training can't tell when to stop. Run `ftk split` first.")

    gpu = torch.cuda.is_available()
    bf16 = gpu and torch.cuda.is_bf16_supported()
    model_kwargs: dict = {"torch_dtype": torch.bfloat16 if bf16 else "auto"}
    if settings.qlora:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16,
        )

    trainer = SFTTrainer(
        model=settings.base,
        train_dataset=Dataset.from_list(_rows(train_set)),
        eval_dataset=Dataset.from_list(_rows(check_set)),
        peft_config=LoraConfig(
            r=settings.rank,
            lora_alpha=settings.alpha or settings.rank * 2,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
        args=SFTConfig(
            output_dir=settings.out,
            num_train_epochs=settings.epochs,
            learning_rate=settings.learning_rate,
            per_device_train_batch_size=settings.batch_size,
            gradient_accumulation_steps=settings.grad_accum,
            max_length=settings.max_length,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            bf16=bf16,
            logging_steps=10,
            report_to="none",
            seed=settings.seed,
            model_init_kwargs=model_kwargs,
        ),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=settings.patience)],
    )
    trainer.train()
    trainer.save_model(settings.out)
    return settings.out


def serve_hint(base: str, out: str, name: str = "tuned") -> str:
    return (
        "Serve the base model with your add-on (vLLM), then point `ftk answer` at it:\n"
        f"    vllm serve {base} --enable-lora --lora-modules {name}={out}\n"
        f"    ftk answer test.jsonl --base-url http://localhost:8000/v1 --model {name} -o answers-new.jsonl"
    )
