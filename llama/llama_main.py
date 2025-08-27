import os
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

def generate_response(model, tokenizer, prompt, max_new_tokens=1000, temperature=0.7, top_p=0.9):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    outputs = model.generate(
        **inputs,
        max_ne
        do_sample=True,      
        temperature=0.3,      
        top_p=0.5,
        repetition_penalty=1.2  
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
        user_input_path = input("\nEnter your prompt path: ")
        
        if user_input_path.lower() in ["exit", "quit"]:
            print("Exiting chat. Goodbye!")
            break
            
        try:
            with open(user_input_path, 'r') as file:
                user_input = file.read()
            
            response = generate_response(model, tokenizer, user_input)
            print("\nModel response:")
            print(response)
        except FileNotFoundError:
            print(f"Error: File '{user_input_path}' not found")
        except Exception as e:
            print(f"Error processing file: {str(e)}")

if __name__ == "__main__":
    interactive_chat()