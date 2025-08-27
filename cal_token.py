from transformers import AutoTokenizer

# 加载 Qwen3-8B 的分词器（使用 HuggingFace 名称）
tokenizer = AutoTokenizer.from_pretrained("/local_home/tanxinhao/Qwen2.5-3B", trust_remote_code=True)

# 输入文本
with open("input/input_rag.txt", "r", encoding="utf-8") as f:
    text = f.read()

# 编码并统计 token 数量
tokens = tokenizer.encode(text)
print(f"Token 数量：{len(tokens)}")
