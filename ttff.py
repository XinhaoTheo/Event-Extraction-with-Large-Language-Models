# Modified main training script
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_from_disk
import torch
import time
import sys
import os
import deepspeed

from CustomDeepSpeedTrainer import CustomDeepSpeedTrainer

# Enhanced cleanup function
def cleanup_and_exit():
    try:
        print("Starting final cleanup...")
        
        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        print("Cleanup completed successfully")
        
    except Exception as e:
        print(f"Final cleanup error: {e}")
        
    finally:
        print("Forcing exit...")
        os._exit(0)  # Force exit

def main(model_path, save_dir):
    # Load model and tokenizer
    deepspeed.init_distributed()

    model_path = model_path
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    # Load datasets
    print("Loading datasets...")
    full_train_dataset = load_from_disk("cache/train_tokenized")
    full_val_dataset = load_from_disk("cache/val_tokenized")

    # Take subset (your working configuration)
    train_subset_size = len(full_train_dataset) // 10
    val_subset_size = len(full_val_dataset) // 10

    import numpy as np
    np.random.seed(42)

    train_indices = np.random.choice(len(full_train_dataset), train_subset_size, replace=False)
    val_indices = np.random.choice(len(full_val_dataset), val_subset_size, replace=False)

    train_dataset = full_train_dataset.select(train_indices)
    val_dataset = full_val_dataset.select(val_indices)

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Val dataset size: {len(val_dataset)}")

    # Create custom trainer
    trainer = CustomDeepSpeedTrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        tokenizer=tokenizer,
        ds_config_path="./configs/ds_config_auto.json",
        batch_size=1,
        num_epochs=3,
        output_dir=save_dir,
        use_lora=True
    )

    if trainer.model.local_rank == 0 and torch.cuda.is_available():
        print(f"\n🔍 Memory Usage After DeepSpeed Initialization:")
        for gpu_id in range(torch.cuda.device_count()):
            with torch.cuda.device(gpu_id):
                allocated = torch.cuda.memory_allocated()/1e9
                reserved = torch.cuda.memory_reserved()/1e9
                print(f"GPU {gpu_id}: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")

    trainer.get_trainable_params_info()

    print("\n=== Starting Training ===")
    print(f"Current time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        trainer.train()
        print("\n=== Training Completed Successfully ===")
        
    except KeyboardInterrupt:
        print("\n🛑 Training interrupted by user (Ctrl+C)")
        # trainer.save_emergency_checkpoint()
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        # trainer.save_emergency_checkpoint()
        raise e
        
    finally:
        print(f"End time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        trainer.cleanup()
        cleanup_and_exit()

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='金融领域事件抽取工具')
    parser.add_argument('--model_path', type=str, required=True, help='"/local_home/tanxinhao/Qwen3-8B"')
    parser.add_argument('--save_dir', type=str, required=True , help='/home/tanxinhao/fintuned_models')
    parser.add_argument("--local_rank", type=int, default=-1, help="local_rank for distributed training on gpus")
    args = parser.parse_args()
    main(model_path=args.model_path, save_dir=args.save_dir)