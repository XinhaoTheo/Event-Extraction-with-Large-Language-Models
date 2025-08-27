import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def load_model(model_path):
    print(f"Loading model from local path: {model_path}")
    
    # Load tokenizer from local path
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True  # Important for DeepSeek/Qwen models
    )
    
    # Load model from local path
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    
    print(f"Model loaded from: {model.config._name_or_path}")
    print(f"Model is on device: {next(model.parameters()).device}")
    
    return model, tokenizer

def generate_response(model, tokenizer, prompt, max_new_tokens=2048, temperature=0.3):
    if "deepseek" in model.config._name_or_path.lower() or "qwen" in model.config._name_or_path.lower():
        formatted_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    else:
        formatted_prompt = prompt
    
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=0.95,
        repetition_penalty=1.1
    )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    if prompt in response:
        response = response.replace(prompt, "").strip()
    
    return response

def interactive_chat():
    # Update this to your local model path where you downloaded the model
    model_path = "/local_home/tanxinhao/DeepSeek-R1-Distill-Qwen-14B"
    
    model, tokenizer = load_model(model_path)
    
    print("\n" + "="*50)
    print("Interactive DeepSeek Chat")
    print("Type 'exit' to end the conversation")
    print("="*50 + "\n")
    
    while True:
        # You can keep your file-based input or modify for direct console input
        user_input_path = input("\nEnter your prompt path (or type 'direct' for console input): ")
        
        if user_input_path.lower() in ["exit", "quit"]:
            print("Exiting chat. Goodbye!")
            break
        
        try:
            if user_input_path.lower() == "direct":
                user_input = input("Enter your prompt directly: ")
            else:
                with open(user_input_path, 'r') as file:
                    user_input = file.read()
            
            response = generate_response(model, tokenizer, user_input)
            print("\nMODEL RESPONSE:")
            print(response)
        except FileNotFoundError:
            print(f"Error: File '{user_input_path}' not found")
        except Exception as e:
            print(f"Error processing: {str(e)}")

if __name__ == "__main__":
    interactive_chat()