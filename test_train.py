from transformers import AutoModelForCausalLM, Trainer, TrainingArguments
from datasets import Dataset
import torch


model = AutoModelForCausalLM.from_pretrained("/local_home/tanxinhao/Qwen2.5-3B", torch_dtype=torch.bfloat16)
dataset = Dataset.from_dict({
    "input_ids": [[1, 2, 3, 4]], 
    "attention_mask": [[1, 1, 1, 1]], 
    "labels": [[1, 2, 3, 4]]
})

args = TrainingArguments(
    output_dir="./test",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    learning_rate=0.0002,
    weight_decay=0.01,
    adam_beta1=0.9,
    adam_beta2=0.999,
    adam_epsilon=1e-08,
    bf16=True,
    fp16=False,
    num_train_epochs=3,  # Explicitly set epochs
    max_steps=-1,  # Use -1 to disable max_steps
    deepspeed="./configs/ds_config.json",
    save_strategy="epoch",
    eval_strategy="epoch",
    logging_strategy="epoch"
)

# 参数检查
print("\n--- 参数一致性检查 ---")
print(f"per_device_train_batch_size: {args.per_device_train_batch_size} (需=1)")
print(f"gradient_accumulation_steps: {args.gradient_accumulation_steps} (需=1)")
print(f"learning_rate: {args.learning_rate} (需=0.0002)")
print(f"weight_decay: {args.weight_decay} (需=0.01)")
print(f"num_train_epochs: {args.num_train_epochs} (需=3)")
print(f"max_steps: {args.max_steps} (需=-1)")

trainer = Trainer(model, args, train_dataset=dataset)
trainer.train()