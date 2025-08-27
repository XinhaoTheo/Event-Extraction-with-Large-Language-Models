#!/usr/bin/env python3
"""
Debug LoRA training to see if parameters are actually being trained
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType

def debug_lora_setup():
    """Check if LoRA is set up correctly"""
    
    print("🔍 DEBUGGING LoRA SETUP")
    print("="*50)
    
    # Load base model
    model_path = "/local_home/tanxinhao/Qwen2.5-3B"
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16)
    
    print("Base model loaded")
    
    # Apply LoRA
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
    )
    
    peft_model = get_peft_model(model, lora_config)
    
    # Print trainable parameters
    print("\n📊 PARAMETER ANALYSIS:")
    peft_model.print_trainable_parameters()
    
    # Check specific parameters
    total_params = sum(p.numel() for p in peft_model.parameters())
    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Percentage trainable: {100 * trainable_params / total_params:.4f}%")
    
    # Check if any parameters require gradients
    if trainable_params == 0:
        print("🚨 ERROR: No parameters are trainable!")
        return False
    
    # Check specific LoRA modules
    print(f"\n🔍 LoRA MODULES:")
    lora_modules = []
    for name, module in peft_model.named_modules():
        if hasattr(module, 'lora_A') or hasattr(module, 'lora_B'):
            lora_modules.append(name)
            print(f"  Found LoRA module: {name}")
    
    if not lora_modules:
        print("🚨 ERROR: No LoRA modules found!")
        return False
    
    print(f"✅ Found {len(lora_modules)} LoRA modules")
    return True

def check_gradient_flow():
    """Check if gradients are flowing during training"""
    
    print("\n🔍 CHECKING GRADIENT FLOW")
    print("="*50)
    
    # This is a simplified version of what happens during training
    model_path = "/local_home/tanxinhao/Qwen2.5-3B"
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    
    # Apply LoRA
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    )
    
    peft_model = get_peft_model(model, lora_config)
    peft_model.train()
    
    # Create a simple training example
    text = "Hello, how are you today? I am fine, thank you."
    tokens = tokenizer(text, return_tensors="pt", max_length=50, truncation=True)
    
    # Forward pass
    outputs = peft_model(**tokens, labels=tokens['input_ids'])
    loss = outputs.loss
    
    print(f"Forward pass loss: {loss.item():.6f}")
    
    if loss.item() == 0.0:
        print("🚨 ERROR: Loss is 0.0 - this shouldn't happen!")
        return False
    
    # Backward pass
    loss.backward()
    
    # Check gradients
    grad_count = 0
    total_grad_norm = 0.0
    
    for name, param in peft_model.named_parameters():
        if param.requires_grad and param.grad is not None:
            grad_norm = param.grad.norm().item()
            if grad_norm > 0:
                grad_count += 1
                total_grad_norm += grad_norm
                if grad_count <= 3:  # Print first few
                    print(f"  {name}: grad_norm = {grad_norm:.6f}")
    
    print(f"Parameters with non-zero gradients: {grad_count}")
    print(f"Total gradient norm: {total_grad_norm:.6f}")
    
    if grad_count == 0:
        print("🚨 ERROR: No gradients found!")
        return False
    
    print("✅ Gradients are flowing correctly")
    return True

def main():
    print("🚀 DEBUGGING LoRA TRAINING ISSUES")
    print("="*60)
    
    # Check LoRA setup
    lora_ok = debug_lora_setup()
    
    # Check gradient flow
    if lora_ok:
        grad_ok = check_gradient_flow()
    else:
        grad_ok = False
    
    print("\n" + "="*60)
    print("🎯 DIAGNOSIS:")
    print("="*60)
    
    if not lora_ok:
        print("❌ LoRA setup has issues")
    elif not grad_ok:
        print("❌ Gradient flow has issues")
    else:
        print("✅ LoRA setup looks correct")
        print("🤔 The problem might be in your training data")
        print("   Run the data debugging script to check your dataset")

if __name__ == "__main__":
    main()