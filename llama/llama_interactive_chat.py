import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def load_model(model_path):
    print(f"Loading model from: {model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True
    )
    
    print(f"Model loaded from: {model.config._name_or_path}")
    print(f"Model's actual disk location: {model.config._name_or_path if not hasattr(model.config, '_resolved_model_path') else model.config._resolved_model_path}")
    print(f"Model is on device: {next(model.parameters()).device}")
    
    return model, tokenizer

def generate_response(model, tokenizer, prompt, max_new_tokens=150, temperature=0.7, top_p=0.9):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
    )
    
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def interactive_chat():
    model_path = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    model, tokenizer = load_model(model_path)
    
    print("\n" + "="*50)
    print("Interactive Llama Chat")
    print("Type 'exit' to end the conversation")
    print("="*50 + "\n")
    
    while True:
        user_input = input("\nEnter your prompt: ")
        
        if user_input.lower() in ["exit", "quit"]:
            print("Exiting chat. Goodbye!")
            break
        
        response = generate_response(model, tokenizer, user_input)
        print("\nModel response:")
        print(response)

if __name__ == "__main__":
    interactive_chat()