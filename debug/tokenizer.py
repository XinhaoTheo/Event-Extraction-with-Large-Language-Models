import os
import json
from datasets import Dataset
from transformers import AutoTokenizer

# === 配置路径 ===
model_path = "/local_home/tanxinhao/Qwen2.5-3B"
train_path = "../data/ccks2022/split_data/train.json"
val_path = "../data/ccks2022/split_data/validation.json"
prompt_template_path = "../input/input.txt"
save_dir = "../cache"

# === 初始化 Qwen tokenizer ===
tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    trust_remote_code=True,
    pad_token="<|endoftext|>",
    use_fast=False
)
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({'pad_token': '[PAD]'})

# === 加载 prompt 模板 ===
with open(prompt_template_path, "r", encoding="utf-8") as f:
    prompt_template = f.read().strip()

# === 数据格式化函数 ===
def format_with_prompt_template(example):
    input_part = json.dumps({
        "textId": example["textId"],
        "text": example["text"]
    }, ensure_ascii=False)
    
    prompt = f"{prompt_template}\n{input_part}"
    output = json.dumps({
        "textId": example["textId"],
        "eventTags": example["eventTags"]
    }, ensure_ascii=False)
    
    return {"input": prompt, "output": output}

# === 🔧 FIXED tokenizer 函数 ===
def tokenize_function(example, max_length=1024):
    # Create full conversation: input + output
    full_text = example["input"] + "\n" + example["output"]
    
    # Tokenize the full conversation
    tokenized = tokenizer(
        full_text,
        max_length=max_length,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )
    
    # For causal LM, input_ids and labels should be the same
    # The model learns to predict next token given previous tokens
    input_ids = tokenized["input_ids"].squeeze(0)
    attention_mask = tokenized["attention_mask"].squeeze(0)
    
    # Optional: Mask the input part in labels (only learn from output)
    # input_length = len(tokenizer(example["input"])["input_ids"])
    # labels = input_ids.clone()
    # labels[:input_length] = -100  # Ignore input tokens in loss
    
    # For now, use simple approach - learn from full sequence
    labels = input_ids.clone()
    
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }

# === 🔧 添加数据验证函数 ===
def validate_data_diversity(dataset, name, sample_size=10):
    """Check if dataset has diverse samples"""
    print(f"\n🔍 Validating {name} dataset diversity...")
    
    if len(dataset) < sample_size:
        sample_size = len(dataset)
    
    # Check first few samples
    unique_sequences = set()
    for i in range(sample_size):
        sequence_str = str(dataset[i]["input_ids"][:50])  # First 50 tokens
        unique_sequences.add(sequence_str)
    
    print(f"  Checked {sample_size} samples")
    print(f"  Unique sequences (first 50 tokens): {len(unique_sequences)}")
    
    if len(unique_sequences) == 1:
        print(f"  🚨 WARNING: All samples appear identical!")
        return False
    elif len(unique_sequences) < sample_size * 0.5:
        print(f"  ⚠️  Low diversity detected")
        return False
    else:
        print(f"  ✅ Good diversity")
        return True

# === 数据处理流程 ===
print("Loading raw data...")
with open(train_path, "r", encoding="utf-8") as f:
    raw_train = json.load(f)
with open(val_path, "r", encoding="utf-8") as f:
    raw_val = json.load(f)

print(f"Raw train samples: {len(raw_train)}")
print(f"Raw validation samples: {len(raw_val)}")

# Check raw data diversity
print("\n🔍 Checking raw data diversity...")
unique_texts = set()
for example in raw_train[:100]:  # Check first 100
    text_key = example.get("text", "")[:100]  # First 100 chars
    unique_texts.add(text_key)

print(f"Unique text beginnings in first 100 samples: {len(unique_texts)}")
if len(unique_texts) < 50:
    print("⚠️  WARNING: Low diversity in raw data!")

# Format data
print("\nFormatting data...")
formatted_train = [format_with_prompt_template(e) for e in raw_train]
formatted_val = [format_with_prompt_template(e) for e in raw_val]

# Check formatted data diversity
print("\n🔍 Checking formatted data diversity...")
unique_inputs = set()
for example in formatted_train[:100]:
    input_key = example["input"][:200]  # First 200 chars
    unique_inputs.add(input_key)

print(f"Unique input beginnings: {len(unique_inputs)}")

# 应用 tokenization
print("\nTokenizing datasets...")
train_dataset = Dataset.from_list(formatted_train).map(
    tokenize_function, 
    batched=False,
    remove_columns=["input", "output"]
)
val_dataset = Dataset.from_list(formatted_val).map(
    tokenize_function,
    batched=False,
    remove_columns=["input", "output"]
)

# 🔧 验证处理后的数据
train_valid = validate_data_diversity(train_dataset, "train")
val_valid = validate_data_diversity(val_dataset, "validation")

# if not train_valid:
#     print("\n🚨 CRITICAL: Training data lacks diversity!")
#     print("Please check your raw data and preprocessing logic.")
#     exit(1)

# === 保存数据集 ===
os.makedirs(save_dir, exist_ok=True)
train_dataset.save_to_disk(os.path.join(save_dir, "train_tokenized_Qwen_3B"))
val_dataset.save_to_disk(os.path.join(save_dir, "val_tokenized_Qwen_3B"))

print(f"\n✅ 数据集处理完成，已保存至: {save_dir}")
print(f"训练集: {len(train_dataset)} samples")
print(f"验证集: {len(val_dataset)} samples")