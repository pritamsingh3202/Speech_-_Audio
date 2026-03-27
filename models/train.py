# models/train.py — Whisper fine-tuning with Seq2SeqTrainer

import torch
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from transformers import (
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    WhisperProcessor,
)
from config import (
    OUTPUT_DIR, TRAIN_BATCH_SIZE, EVAL_BATCH_SIZE,
    LEARNING_RATE, NUM_EPOCHS, WARMUP_STEPS,
    GRADIENT_ACCUMULATION_STEPS, FP16, SAVE_STEPS,
    EVAL_STEPS, LOGGING_STEPS,
)


@dataclass
class WhisperDataCollator:
    """
    Custom data collator for Whisper fine-tuning.
    Handles padding of input_features and labels separately.
    """
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # Extract input features and convert to tensors
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        # Extract labels and pad
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch = self.processor.tokenizer.pad(
            label_features, return_tensors="pt"
        )

        # Replace padding token id with -100 so it's ignored by loss
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Remove BOS token if present (Whisper adds it during generation)
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels

        return batch


def train_model(model, train_dataset, eval_dataset=None, processor=None):
    """
    Fine-tune Whisper model using Seq2SeqTrainer.

    Args:
        model: WhisperForConditionalGeneration
        train_dataset: HuggingFace Dataset with input_features and labels
        eval_dataset: optional eval HuggingFace Dataset
        processor: WhisperProcessor (required for data collator)

    Returns:
        trained model
    """
    if processor is None:
        raise ValueError("processor is required for WhisperDataCollator")

    # Training arguments
    training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=EVAL_BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
    learning_rate=LEARNING_RATE,
    warmup_steps=WARMUP_STEPS,
    num_train_epochs=NUM_EPOCHS,
    fp16=FP16,
    save_steps=SAVE_STEPS,
    logging_steps=LOGGING_STEPS,
    save_total_limit=2,
    predict_with_generate=True,
    generation_max_length=448,
    report_to="none",
    remove_unused_columns=False,
)

    # Data collator
    data_collator = WhisperDataCollator(processor=processor)

    # Compute metrics function
    def compute_metrics(pred):
        from jiwer import wer
        pred_ids = pred.predictions
        label_ids = pred.label_ids

        # Replace -100 with pad_token_id
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id

        pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)

        wer_score = wer(label_str, pred_str)
        return {"wer": wer_score}

    # Trainer
    # trainer = Seq2SeqTrainer(
    #     model=model,
    #     args=training_args,
    #     train_dataset=train_dataset,
    #     eval_dataset=eval_dataset,
    #     data_collator=data_collator,
    #     compute_metrics=compute_metrics if eval_dataset else None,
    #     tokenizer=processor.feature_extractor,
    # )
    # commit: stable trainer version (no tokenizer issue)

    trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=data_collator,
    compute_metrics=compute_metrics if eval_dataset else None,
    )

    print("[INFO] Starting training...")
    trainer.train()

    # Save final model
    model.save_pretrained(f"{OUTPUT_DIR}/whisper-small-hindi-finetuned")
    processor.save_pretrained(f"{OUTPUT_DIR}/whisper-small-hindi-finetuned")
    print(f"[INFO] Model saved to {OUTPUT_DIR}/whisper-small-hindi-finetuned")

    return model