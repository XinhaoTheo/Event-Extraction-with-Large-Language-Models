import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import DataCollatorForSeq2Seq
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.optim import AdamW
from tqdm import tqdm
import time
from peft import LoraConfig, get_peft_model, TaskType


class SimpleLoRATrainer:
    def __init__(self, model, train_dataset, val_dataset, tokenizer, 
                 batch_size=1, num_epochs=3, output_dir="./finetuned_models/model_name",
                 learning_rate=2e-4, use_lora=True, lora_config=None):
        
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.num_epochs = num_epochs
        self.output_dir = output_dir
        self.use_lora = use_lora
        self.learning_rate = learning_rate
        
        # 设置设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Apply LoRA if requested
        if use_lora:
            if lora_config is None:
                # 与原版保持一致的LoRA配置
                lora_config = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    inference_mode=False,
                    r=16,  # Rank of adaptation
                    lora_alpha=32,  # LoRA scaling parameter
                    lora_dropout=0.1,  # LoRA dropout
                    target_modules=["q_proj", "v_proj"],  # 与原版一致
                )
            
            print("Applying LoRA to model...")
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()  # Show how many parameters are trainable
            
        self.model = model.to(self.device)
        
        # 创建优化器 - 与DeepSpeed版本参数一致
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=0.01,  # 与ds_config_auto.json一致
            betas=(0.9, 0.999),  # 与ds_config_auto.json一致
            eps=1e-08
        )
        
        # Create data collator
        self.data_collator = DataCollatorForSeq2Seq(
            tokenizer, 
            model=model, 
            padding=True,
            return_tensors="pt"
        )

        # Create DataLoader
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,  # 避免多进程问题
            collate_fn=self.data_collator,
            pin_memory=False
        )

        self.val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=self.data_collator,
            pin_memory=False
        )
        
        print(f"Trainer initialized:")
        print(f"  Train batches: {len(self.train_loader)}")
        print(f"  Val batches: {len(self.val_loader)}")
        print(f"  Batch size: {batch_size}")
        print(f"  Learning rate: {learning_rate}")

    def train(self):
        """训练主循环"""
        print(f"\n🚀 Starting Training...")
        self.log_memory("Training Start")
        
        for epoch in range(self.num_epochs):
            print(f"\n==== STARTING EPOCH {epoch+1}/{self.num_epochs} ====")
            self.model.train()
            total_loss = 0
            num_batches = len(self.train_loader)
            
            progress_bar = tqdm(
                self.train_loader, 
                desc=f"Epoch {epoch+1}/{self.num_epochs}",
                leave=True
            )
            
            for batch_idx, batch in enumerate(progress_bar):
                # 移动数据到设备
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                # 前向传播
                outputs = self.model(
                    input_ids=batch["input_ids"], 
                    attention_mask=batch["attention_mask"], 
                    labels=batch["labels"]
                )
                loss = outputs.loss
                
                # 反向传播
                self.optimizer.zero_grad()
                loss.backward()
                
                # 梯度裁剪 - 与DeepSpeed配置一致
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                # 优化器步骤
                self.optimizer.step()

                total_loss += loss.item()
                
                # 更新进度条
                progress_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'avg_loss': f'{total_loss/(batch_idx+1):.4f}'
                })
                
                # 每10步打印日志 - 与原版一致
                if batch_idx % 10 == 0:
                    print(f"Step {batch_idx}: Loss = {loss.item():.4f}")
                    if batch_idx % 50 == 0:  # 每50步记录内存
                        self.log_memory(f"Step {batch_idx}")

            # Epoch结束
            avg_loss = total_loss / num_batches
            print(f"\n==== COMPLETED EPOCH {epoch+1} ====")
            print(f"Average loss: {avg_loss:.4f}")
            self.log_memory(f"Epoch {epoch+1} End")

        # 保存模型
        self.save_model(save_full_checkpoint=True)

    def save_model(self, save_full_checkpoint=True, save_lora_only=False):
        """
        保存模型 - 与原版接口一致
        save_full_checkpoint: 保存完整模型
        save_lora_only: 只保存LoRA adapter
        """
        print(f"\n=== Saving Model ===")
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 保存LoRA adapter (快速保存)
        if self.use_lora and save_lora_only:
            lora_output_dir = os.path.join(self.output_dir, "lora_adapter")
            os.makedirs(lora_output_dir, exist_ok=True)
            
            print("Saving LoRA adapter (fast save)...")
            start_time = time.time()
            self.model.save_pretrained(lora_output_dir)
            save_time = time.time() - start_time
            print(f"LoRA adapter saved in {save_time:.2f} seconds to: {lora_output_dir}")
            
            # 保存tokenizer
            self.tokenizer.save_pretrained(lora_output_dir)
            print(f"=== LoRA Model saved to {lora_output_dir} ===")
        
        # 保存完整模型 (标准PyTorch格式)
        if save_full_checkpoint:
            full_output_dir = os.path.join(self.output_dir, "full_model")
            os.makedirs(full_output_dir, exist_ok=True)
            
            print("Saving full model...")
            start_time = time.time()
            
            if self.use_lora:
                # 保存LoRA模型
                self.model.save_pretrained(full_output_dir)
                print("LoRA model saved.")
                
                # 可选：合并LoRA权重并保存
                try:
                    merged_output_dir = os.path.join(self.output_dir, "merged_model")
                    os.makedirs(merged_output_dir, exist_ok=True)
                    
                    print("Merging LoRA weights and saving merged model...")
                    merged_model = self.model.merge_and_unload()
                    merged_model.save_pretrained(merged_output_dir)
                    print("Merged model saved.")
                except Exception as e:
                    print(f"Failed to save merged model: {e}")
            else:
                # 普通模型保存
                self.model.save_pretrained(full_output_dir)
            
            # 保存tokenizer
            self.tokenizer.save_pretrained(full_output_dir)
            
            save_time = time.time() - start_time
            print(f"Full model saved in {save_time:.2f} seconds to: {full_output_dir}")

    def evaluate(self):
        """验证函数"""
        print("Starting evaluation...")
        self.model.eval()
        total_loss = 0
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            progress_bar = tqdm(self.val_loader, desc="Evaluating")
            
            for batch in progress_bar:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"]
                )
                loss = outputs.loss
                total_loss += loss.item()

        avg_loss = total_loss / num_batches
        print(f"Validation Loss: {avg_loss:.4f}")
        return avg_loss

    def get_trainable_params_info(self):
        """获取可训练参数信息"""
        if self.use_lora:
            if hasattr(self.model, 'print_trainable_parameters'):
                self.model.print_trainable_parameters()
            
            # 手动统计参数
            try:
                total_params = sum(p.numel() for p in self.model.parameters())
                trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
                
                print(f"Total parameters: {total_params:,}")
                print(f"Trainable parameters: {trainable_params:,}")
                print(f"Percentage of trainable parameters: {100 * trainable_params / total_params:.2f}%")
            except Exception as e:
                print(f"Parameter counting failed: {e}")
    
    def log_memory(self, stage_name):
        """记录内存使用"""
        if torch.cuda.is_available():
            print(f"\n🔍 Memory Usage - {stage_name}:")
            for gpu_id in range(torch.cuda.device_count()):
                allocated = torch.cuda.memory_allocated(gpu_id) / 1e9
                reserved = torch.cuda.memory_reserved(gpu_id) / 1e9
                print(f"  GPU {gpu_id}: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")

    def cleanup(self):
        """清理资源"""
        try:
            print("Starting cleanup...")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("Cleanup completed")
        except Exception as e:
            print(f"Cleanup error: {e}")


# 主训练脚本
def main(model_path, save_dir):
    print(f"🚀 Simple LoRA Training Script")
    print(f"Model: {model_path}")
    print(f"Save to: {save_dir}")
    
    # 加载模型和tokenizer
    print("Loading model and tokenizer...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    
    # 设置pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 加载数据集
    print("Loading datasets...")
    from datasets import load_from_disk
    full_train_dataset = load_from_disk("cache/train_tokenized")
    full_val_dataset = load_from_disk("cache/val_tokenized")

    # 取子集 - 与原版配置一致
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

    # 创建训练器 - 参数与原版一致
    trainer = SimpleLoRATrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        tokenizer=tokenizer,
        batch_size=1,  # 与原版一致
        num_epochs=3,  # 与原版一致
        output_dir=save_dir,
        learning_rate=2e-4,  # 与ds_config一致
        use_lora=True
    )

    # 显示参数信息
    trainer.get_trainable_params_info()
    trainer.log_memory("Initialization Complete")

    print("\n=== Starting Training ===")
    print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        trainer.train()
        print("\n=== Training Completed Successfully ===")
        
    except KeyboardInterrupt:
        print("\n🛑 Training interrupted by user (Ctrl+C)")
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        raise e
        
    finally:
        print(f"End time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        trainer.cleanup()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Simple LoRA Training (No DeepSpeed)')
    parser.add_argument('--model_path', type=str, required=True, help='Model path')
    parser.add_argument('--save_dir', type=str, required=True, help='Save directory')
    args = parser.parse_args()
    
    main(model_path=args.model_path, save_dir=args.save_dir)