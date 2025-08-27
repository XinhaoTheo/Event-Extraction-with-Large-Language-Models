import os
# Enhanced NCCL settings for stability
os.environ["NCCL_TIMEOUT"] = "7200"  # 2 hours
os.environ["NCCL_BLOCKING_WAIT"] = "1"  # Force blocking wait
os.environ["NCCL_ASYNC_ERROR_HANDLING"] = "0"  # Disable async error handling
os.environ["NCCL_DEBUG"] = "WARN"

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import DataCollatorForSeq2Seq
from transformers import AutoModelForCausalLM, AutoTokenizer

import deepspeed
from tqdm import tqdm
import time
from peft import LoraConfig, get_peft_model, TaskType


class CustomDeepSpeedTrainer:
    def __init__(self, model, train_dataset, val_dataset, tokenizer, ds_config_path, 
                 batch_size=1, num_epochs=3, output_dir="./finetuned_models/model_name",
                  use_lora=True, lora_config=None):
        self.tokenizer = tokenizer
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.num_epochs = num_epochs
        self.output_dir = output_dir
        self.use_lora = use_lora
        
        # Apply LoRA if requested
        if use_lora:
            if lora_config is None:
                # Default LoRA configuration - you can customize these
                lora_config = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    inference_mode=False,
                    r=4,  # Rank of adaptation
                    lora_alpha=8,  # LoRA scaling parameter
                    lora_dropout=0.1,  # LoRA dropout
                    # target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    #               "gate_proj", "up_proj", "down_proj"]
                    target_modules=["q_proj", "v_proj"],
                )
            
            print("Applying LoRA to model...")
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()  # Show how many parameters are trainable
            
        self.model_before_deepspeed = model
        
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
            num_workers=0,  # Avoid multiprocessing issues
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

        # Initialize with DeepSpeed
        print("Initializing DeepSpeed...")

        self.model, self.optimizer, _, _ = deepspeed.initialize(
            model=model,
            model_parameters=model.parameters(),
            config=ds_config_path,
        )
        
        self.device = self.model.local_rank
        print(f"DeepSpeed initialized. Local rank: {self.device}")

    def train(self):        
        for epoch in range(self.num_epochs):
            print(f"\n==== STARTING EPOCH {epoch+1}/{self.num_epochs} ====")
            self.model.train()
            total_loss = 0
            num_batches = len(self.train_loader)
            
            progress_bar = tqdm(
                self.train_loader, 
                desc=f"Epoch {epoch+1}/{self.num_epochs}",
                disable=self.model.local_rank != 0  # Only show progress on rank 0
            )
            
            for batch_idx, batch in enumerate(progress_bar):
                try:
                    batch = {k: v.to(self.model.device) for k, v in batch.items()}
                    
                    # 添加数据检查
                    if batch_idx % 100 == 0 and self.model.local_rank == 0:
                        print(f"\n=== 第{batch_idx}步详细诊断 ===")
                        print(f"Input shape: {batch['input_ids'].shape}")
                        print(f"Labels shape: {batch['labels'].shape}")
                        print(f"Input range: {batch['input_ids'].min().item()} - {batch['input_ids'].max().item()}")
                        print(f"Labels range: {batch['labels'].min().item()} - {batch['labels'].max().item()}")
                        
                        # 检查labels中有多少个-100（padding tokens）
                        valid_labels = (batch['labels'] != -100).sum().item()
                        total_labels = batch['labels'].numel()
                        print(f"有效labels: {valid_labels}/{total_labels} ({100*valid_labels/total_labels:.1f}%)")
                    
                    # Forward pass
                    outputs = self.model(
                        input_ids=batch["input_ids"], 
                        attention_mask=batch["attention_mask"], 
                        labels=batch["labels"]
                    )
                    loss = outputs.loss
                    
                    # 详细loss检查
                    if batch_idx % 10 == 0 and self.model.local_rank == 0:
                        raw_loss = loss.item()
                        print(f"\n--- Step {batch_idx} Loss 诊断 ---")
                        print(f"原始loss值: {raw_loss}")
                        print(f"loss是否为nan: {torch.isnan(loss).item()}")
                        print(f"loss是否为inf: {torch.isinf(loss).item()}")
                        
                        if hasattr(outputs, 'logits'):
                            logits = outputs.logits
                            print(f"Logits shape: {logits.shape}")
                            print(f"Logits range: {logits.min().item():.4f} - {logits.max().item():.4f}")
                            print(f"Logits mean: {logits.mean().item():.4f}")
                            print(f"Logits std: {logits.std().item():.4f}")
                            print(f"Logits有nan: {torch.isnan(logits).any().item()}")
                            print(f"Logits有inf: {torch.isinf(logits).any().item()}")
                        
                        # 检查学习率
                        if hasattr(self.model, 'get_lr'):
                            current_lr = self.model.get_lr()
                            print(f"当前学习率: {current_lr}")
                        
                    # 检查loss是否异常
                    if torch.isnan(loss) or torch.isinf(loss) or loss.item() < 1e-10:
                        print(f"⚠️ 异常loss检测到在步骤 {batch_idx}: {loss.item()}")
                        print("保存紧急检查点并停止训练...")
                        self.save_emergency_checkpoint()
                        raise ValueError(f"异常loss值: {loss.item()}")
                    
                    # Backward pass
                    self.model.backward(loss)
                    
                    # 检查梯度
                    if batch_idx % 50 == 0 and self.model.local_rank == 0:
                        total_norm = 0
                        param_count = 0
                        for name, param in self.model.named_parameters():
                            if param.grad is not None and param.requires_grad:
                                param_norm = param.grad.data.norm(2)
                                total_norm += param_norm.item() ** 2
                                param_count += 1
                        
                        if param_count > 0:
                            total_norm = total_norm ** (1. / 2)
                            print(f"梯度norm: {total_norm:.6f}, 参数数量: {param_count}")
                            
                            if total_norm < 1e-8:
                                print("⚠️ 梯度过小，可能存在梯度消失问题")
                            elif total_norm > 100:
                                print("⚠️ 梯度过大，可能存在梯度爆炸问题")
                    
                    self.model.step()
                    
                    total_loss += loss.item()
                    
                    # Update progress bar
                    if self.model.local_rank == 0:
                        progress_bar.set_postfix({
                            'loss': f'{loss.item():.6f}',  # 增加精度
                            'avg_loss': f'{total_loss/(batch_idx+1):.6f}',
                            'total_loss': f'{total_loss:.6f}'  # 添加总loss
                        })
                    
                    # Log every 10 steps
                    if batch_idx % 10 == 0 and self.model.local_rank == 0:
                        print(f"Step {batch_idx}: Loss = {loss.item():.6f}, Total = {total_loss:.6f}, Avg = {total_loss/(batch_idx+1):.6f}")
                        
                except Exception as e:
                    print(f"❌ 训练循环异常在步骤 {batch_idx}: {e}")
                    print("保存紧急检查点...")
                    try:
                        self.save_emergency_checkpoint()
                    except:
                        pass
                    raise e

        # Save model
        self.save_model(save_full_checkpoint=True)

    def save_model(self, save_full_checkpoint=True, save_lora_only=False):
        """
        改进的保存方法
        save_full_checkpoint: 是否保存完整DeepSpeed检查点
        save_lora_only: 如果使用LoRA，是否只保存LoRA adapter
        """
        if self.model.local_rank == 0:
            print(f"\n=== Saving Model ===")
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 如果使用LoRA且只想保存LoRA
        if self.use_lora and save_lora_only and self.model.local_rank == 0:
            lora_output_dir = os.path.join(self.output_dir, "lora_adapter")
            os.makedirs(lora_output_dir, exist_ok=True)
            
            # Extract the original model before DeepSpeed wrapping
            if hasattr(self.model, 'module'):
                peft_model = self.model.module
            else:
                peft_model = self.model_before_deepspeed
                
            print("Saving LoRA adapter (fast save)...")
            start_time = time.time()
            peft_model.save_pretrained(lora_output_dir)
            save_time = time.time() - start_time
            print(f"LoRA adapter saved in {save_time:.2f} seconds to: {lora_output_dir}")
            
            # Save tokenizer
            self.tokenizer.save_pretrained(lora_output_dir)
            print(f"=== LoRA Model saved to {lora_output_dir} ===")
        
        # 保存完整DeepSpeed检查点（你想要的方式）
        if save_full_checkpoint:
            save_full_checkpoint_dir = os.path.join(self.output_dir, "full_deepspeed_checkpoint")
            if self.model.local_rank == 0:
                print("Saving full DeepSpeed checkpoint (this will take a while)...")
                if self.use_lora:
                    print("⚠️  Warning: Saving full checkpoint with LoRA will be large and slow!")
            
            start_time = time.time()
            self.model.save_checkpoint(save_full_checkpoint_dir)
            
            if self.model.local_rank == 0:
                save_time = time.time() - start_time
                print(f"Full checkpoint saved in {save_time:.2f} seconds")
                
                # Save tokenizer
                self.tokenizer.save_pretrained(save_full_checkpoint_dir)
                print(f"=== Full Model saved to {save_full_checkpoint_dir} ===")
                
        # 可选：同时保存标准transformers格式（便于后续使用）
        # if self.use_lora and self.model.local_rank == 0:
        #     try:
        #         # 合并LoRA权重并保存为标准格式
        #         transformers_output_dir = os.path.join(self.output_dir, "merged_model")
        #         os.makedirs(transformers_output_dir, exist_ok=True)
                
        #         print("Saving merged model in transformers format...")
        #         start_time = time.time()
                
        #         # 获取PEFT模型
        #         if hasattr(self.model, 'module'):
        #             peft_model = self.model.module
        #         else:
        #             peft_model = self.model_before_deepspeed
                
        #         # 合并LoRA权重
        #         merged_model = peft_model.merge_and_unload()
        #         merged_model.save_pretrained(transformers_output_dir)
        #         self.tokenizer.save_pretrained(transformers_output_dir)
                
        #         save_time = time.time() - start_time
        #         print(f"Merged model saved in {save_time:.2f} seconds to: {transformers_output_dir}")
                
        #     except Exception as e:
        #         print(f"Failed to save merged model: {e}")
        #         print("This is normal if you want only DeepSpeed checkpoint format")
    
    def save_emergency_checkpoint(self):
        """紧急保存检查点"""
        if self.model.local_rank == 0:
            print("\n💾 Saving emergency checkpoint...")
        
        emergency_dir = os.path.join(self.output_dir, "emergency_checkpoint")
        os.makedirs(emergency_dir, exist_ok=True)
        
        try:
            start_time = time.time()
            self.model.save_checkpoint(emergency_dir)
            
            if self.model.local_rank == 0:
                self.tokenizer.save_pretrained(emergency_dir)
                save_time = time.time() - start_time
                print(f"✅ Emergency checkpoint saved in {save_time:.2f} seconds to: {emergency_dir}")
        except Exception as e:
            if self.model.local_rank == 0:
                print(f"❌ Failed to save emergency checkpoint: {e}")

    def evaluate(self):
        self.model.eval()
        total_loss = 0
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            progress_bar = tqdm(
                self.val_loader, 
                desc="Evaluating",
                disable=self.model.local_rank != 0
            )
            
            for batch in progress_bar:
                batch = {k: v.to(self.model.device) for k, v in batch.items()}
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"]
                )
                loss = outputs.loss
                total_loss += loss.item()

        avg_loss = total_loss / num_batches
        if self.model.local_rank == 0:
            print(f"Validation Loss: {avg_loss:.4f}")
        return avg_loss

    def cleanup(self):
        """Clean shutdown of DeepSpeed"""
        try:
            if self.model.local_rank == 0:
                print("Starting DeepSpeed cleanup...")
            
            # DeepSpeed cleanup
            if hasattr(self.model, 'destroy'):
                self.model.destroy()
            
            # Clear CUDA cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
            if self.model.local_rank == 0:
                print("DeepSpeed cleanup completed")
                
        except Exception as e:
            print(f"Cleanup error: {e}")
    
    def get_trainable_params_info(self):
        """Get information about trainable parameters"""
        if self.use_lora and self.model.local_rank == 0:
            if hasattr(self.model, 'module'):
                peft_model = self.model.module
            else:
                peft_model = self.model_before_deepspeed
            
            if hasattr(peft_model, 'print_trainable_parameters'):
                peft_model.print_trainable_parameters()
            
            # Count parameters manually - 修复版本
            try:
                total_params = sum(p.numel() for p in peft_model.parameters())
                trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
                
                if total_params > 0:
                    print(f"Total parameters: {total_params:,}")
                    print(f"Trainable parameters: {trainable_params:,}")
                    print(f"Percentage of trainable parameters: {100 * trainable_params / total_params:.2f}%")
                else:
                    print("⚠️  Could not count parameters properly after DeepSpeed wrapping")
                    print("ℹ️  The PEFT library output above shows the correct trainable parameter count")
            except Exception as e:
                print(f"⚠️  Parameter counting failed: {e}")
                print("ℹ️  The PEFT library output above shows the correct trainable parameter count")