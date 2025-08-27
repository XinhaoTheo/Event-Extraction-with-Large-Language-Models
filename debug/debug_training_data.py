#!/usr/bin/env python3
"""
Debug script to check your training data
"""

from datasets import load_from_disk
from transformers import AutoTokenizer, DataCollatorForSeq2Seq, AutoModelForCausalLM
import torch
import numpy as np

def debug_dataset():
    """Check the training dataset for issues - MODIFIED to check LAST tokens for diversity"""
    
    print("🔍 DEBUGGING TRAINING DATA (Checking LAST tokens for diversity)")
    print("="*50)
    
    # Load your exact dataset
    train_dataset = load_from_disk("../cache/train_tokenized_Qwen_3B")
    
    print(f"Dataset size: {len(train_dataset)}")
    print(f"Dataset features: {train_dataset.features}")
    
    # Check first few samples - focus on LAST tokens
    for i in range(min(5, len(train_dataset))):
        sample = train_dataset[i]
        print(f"\n--- Sample {i} ---")
        print(f"Keys: {list(sample.keys())}")
        
        if 'input_ids' in sample:
            print(f"Input IDs length: {len(sample['input_ids'])}")
            print(f"Input IDs (first 10): {sample['input_ids'][:10]}")
            print(f"Input IDs (middle): {sample['input_ids'][400:410]}")  # Check middle
            print(f"Input IDs (last 20): {sample['input_ids'][-20:]}")   # Check end
            
        if 'labels' in sample:
            print(f"Labels length: {len(sample['labels'])}")
            print(f"Labels (first 10): {sample['labels'][:10]}")
            print(f"Labels (last 20): {sample['labels'][-20:]}")
            
            # Check for -100 (ignore tokens)
            labels_array = np.array(sample['labels'])
            ignore_count = np.sum(labels_array == -100)
            valid_count = np.sum(labels_array != -100)
            
            print(f"Ignore tokens (-100): {ignore_count}")
            print(f"Valid tokens: {valid_count}")
            print(f"Percentage ignored: {100 * ignore_count / len(labels_array):.1f}%")
            
            if valid_count == 0:
                print("🚨 ERROR: All labels are -100 (ignored)!")
                
        if 'attention_mask' in sample:
            print(f"Attention mask sum: {sum(sample['attention_mask'])}")
    
    # NEW: Check diversity in LAST tokens across samples
    print(f"\n🔍 CHECKING DIVERSITY IN LAST TOKENS")
    print("-"*40)
    
    sample_size = min(20, len(train_dataset))
    
    # Check last 50 tokens for diversity
    unique_endings = set()
    unique_middles = set()
    
    for i in range(sample_size):
        sample = train_dataset[i]
        if 'input_ids' in sample and len(sample['input_ids']) >= 50:
            # Last 50 tokens
            ending = tuple(sample['input_ids'][-50:])
            unique_endings.add(ending)
            
            # Middle section (around position 400-450)
            if len(sample['input_ids']) >= 450:
                middle = tuple(sample['input_ids'][400:450])
                unique_middles.add(middle)
    
    print(f"Samples checked: {sample_size}")
    print(f"Unique last 50 tokens: {len(unique_endings)}")
    print(f"Unique middle sections (pos 400-450): {len(unique_middles)}")
    
    if len(unique_endings) == 1:
        print("🚨 WARNING: All samples have identical LAST 50 tokens!")
    elif len(unique_endings) < sample_size * 0.5:
        print("⚠️  Low diversity in ending tokens")
    else:
        print("✅ Good diversity in ending tokens")
    
    if len(unique_middles) == 1:
        print("🚨 WARNING: All samples have identical MIDDLE sections!")
    elif len(unique_middles) < sample_size * 0.5:
        print("⚠️  Low diversity in middle sections")
    else:
        print("✅ Good diversity in middle sections")
    
    # NEW: Find where sequences start to differ - CHECK FROM THE END
    print(f"\n🔍 FINDING WHERE DIVERSITY STARTS (checking from END backwards)")
    print("-"*40)
    
    if len(train_dataset) >= 2:
        ref_sample = train_dataset[0]['input_ids']
        seq_length = len(ref_sample)
        
        print(f"Sequence length: {seq_length} tokens")
        
        # Check from the end backwards at different distances
        for distance_from_end in [10, 20, 50, 100, 200, 300, 500]:
            if seq_length > distance_from_end + 10:
                start_pos = seq_length - distance_from_end - 10
                end_pos = seq_length - distance_from_end
                
                different_count = 0
                for i in range(1, min(10, len(train_dataset))):
                    compare_sample = train_dataset[i]['input_ids']
                    if len(compare_sample) >= seq_length:  # Same length check
                        ref_section = ref_sample[start_pos:end_pos]
                        comp_section = compare_sample[start_pos:end_pos]
                        if ref_section != comp_section:
                            different_count += 1
                
                print(f"Last {distance_from_end} tokens area: {different_count}/9 samples different")
                
                if different_count >= 7:  # Most samples are different
                    print(f"  ✅ Diversity found {distance_from_end} tokens from end")
                    
                    # Show what the diverse content looks like
                    if distance_from_end <= 50:  # Only for close to end
                        try:
                            # Load tokenizer to decode
                            model_path = "/local_home/tanxinhao/Qwen2.5-3B"
                            from transformers import AutoTokenizer
                            tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
                            
                            print(f"  Sample content at {distance_from_end} from end:")
                            for j in range(min(3, len(train_dataset))):
                                sample_section = train_dataset[j]['input_ids'][start_pos:end_pos]
                                decoded = tokenizer.decode(sample_section, skip_special_tokens=True)
                                print(f"    Sample {j}: {decoded[:100]}...")
                        except:
                            pass
                    break
                elif different_count == 0:
                    print(f"  ❌ Still identical {distance_from_end} tokens from end")
                else:
                    print(f"  ⚠️  Some diversity {distance_from_end} tokens from end")
        
        # Check the very end for diversity
        print(f"\n🔍 CHECKING VERY END OF SEQUENCES")
        print("-"*30)
        
        # Last 5, 10, 20 tokens
        for last_n in [5, 10, 20]:
            unique_ends = set()
            for i in range(min(10, len(train_dataset))):
                sample = train_dataset[i]['input_ids']
                if len(sample) >= last_n:
                    ending = tuple(sample[-last_n:])
                    unique_ends.add(ending)
            
            print(f"Last {last_n} tokens: {len(unique_ends)} unique endings")
            
            if len(unique_ends) == 1:
                print(f"  ❌ All samples end identically")
            else:
                print(f"  ✅ Found {len(unique_ends)} different endings")
                
                # Show the different endings
                if last_n <= 10 and len(unique_ends) <= 5:
                    try:
                        model_path = "/local_home/tanxinhao/Qwen2.5-3B"
                        from transformers import AutoTokenizer
                        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
                        
                        print(f"  Different last {last_n} token endings:")
                        shown_endings = set()
                        for i in range(min(5, len(train_dataset))):
                            ending = tuple(train_dataset[i]['input_ids'][-last_n:])
                            if ending not in shown_endings:
                                decoded = tokenizer.decode(list(ending), skip_special_tokens=True)
                                print(f"    '{decoded}'")
                                shown_endings.add(ending)
                                if len(shown_endings) >= 3:
                                    break
                    except:
                        pass
        
        # FINAL CHECK: Are all samples 100% identical?
        print(f"\n🔍 FINAL CHECK: COMPLETE SEQUENCE COMPARISON")
        print("="*50)
        
        reference_sequence = train_dataset[0]['input_ids']
        completely_identical = True
        partially_identical = 0
        
        print(f"Comparing first 10 samples against reference (sample 0)...")
        
        for i in range(1, min(10, len(train_dataset))):
            compare_sequence = train_dataset[i]['input_ids']
            
            # Check if lengths are same
            if len(reference_sequence) != len(compare_sequence):
                print(f"Sample {i}: Different length ({len(compare_sequence)} vs {len(reference_sequence)})")
                completely_identical = False
                continue
            
            # Check token by token
            differences = []
            for pos in range(len(reference_sequence)):
                if reference_sequence[pos] != compare_sequence[pos]:
                    differences.append(pos)
            
            if len(differences) == 0:
                print(f"Sample {i}: 100% IDENTICAL ❌")
                partially_identical += 1
            else:
                print(f"Sample {i}: {len(differences)} differences at positions: {differences[:10]}...")
                completely_identical = False
                
                # Show first few differences
                if len(differences) <= 5:
                    try:
                        model_path = "/local_home/tanxinhao/Qwen2.5-3B"
                        from transformers import AutoTokenizer
                        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
                        
                        for diff_pos in differences[:3]:
                            ref_token = tokenizer.decode([reference_sequence[diff_pos]])
                            comp_token = tokenizer.decode([compare_sequence[diff_pos]])
                            print(f"    Pos {diff_pos}: '{ref_token}' vs '{comp_token}'")
                    except:
                        pass
        
        print(f"\n🎯 FINAL DIAGNOSIS:")
        if completely_identical and partially_identical == 9:
            print("🚨 CRITICAL: ALL 10 SAMPLES ARE 100% IDENTICAL!")
            print("   This explains the 0.0000 loss perfectly.")
            print("   Your data preprocessing is creating duplicate sequences.")
            print("   The model memorizes the single pattern instantly.")
        elif partially_identical >= 7:
            print("🚨 SEVERE: Most samples are identical")
            print(f"   {partially_identical}/9 samples are 100% identical")
        elif partially_identical >= 3:
            print("⚠️  WARNING: Some samples are identical")
            print(f"   {partially_identical}/9 samples are 100% identical")
        else:
            print("✅ GOOD: Samples have differences")
            print("   The problem might be elsewhere")
    
    return train_dataset

def debug_data_collator():
    """Test the data collator"""
    
    print("\n🔍 DEBUGGING DATA COLLATOR")
    print("="*50)
    
    # Load components
    model_path = "/local_home/tanxinhao/Qwen2.5-3B"
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16)
    
    train_dataset = load_from_disk("../cache/train_tokenized_Qwen_3B")
    
    # Create data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True
    )
    
    # Test collator with a small batch
    sample_batch = [train_dataset[i] for i in range(min(2, len(train_dataset)))]
    
    print(f"Raw batch size: {len(sample_batch)}")
    
    # Collate the batch
    collated_batch = data_collator(sample_batch)
    
    print(f"Collated batch keys: {list(collated_batch.keys())}")
    
    for key, tensor in collated_batch.items():
        if isinstance(tensor, torch.Tensor):
            print(f"{key}: shape={tensor.shape}, dtype={tensor.dtype}")
            
            if key == 'labels':
                # Check labels specifically
                unique_values, counts = torch.unique(tensor, return_counts=True)
                print(f"  Unique label values: {unique_values[:10].tolist()}")
                print(f"  Counts: {counts[:10].tolist()}")
                
                ignore_count = torch.sum(tensor == -100).item()
                total_count = tensor.numel()
                print(f"  Ignore tokens: {ignore_count}/{total_count} ({100*ignore_count/total_count:.1f}%)")

def debug_model_forward():
    """Test a forward pass"""
    
    print("\n🔍 DEBUGGING MODEL FORWARD PASS")
    print("="*50)
    
    # Load everything
    model_path = "/local_home/tanxinhao/Qwen2.5-3B"
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16)
    
    train_dataset = load_from_disk("../cache/train_tokenized_Qwen_3B")
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding=True)
    
    # Get one batch
    sample = [train_dataset[0]]
    batch = data_collator(sample)
    
    # Forward pass
    with torch.no_grad():
        outputs = model(**batch)
        
    print(f"Loss: {outputs.loss}")
    print(f"Loss type: {type(outputs.loss)}")
    
    if outputs.loss is not None:
        if outputs.loss.item() == 0.0:
            print("🚨 ERROR: Loss is exactly 0.0!")
        elif torch.isnan(outputs.loss):
            print("🚨 ERROR: Loss is NaN!")
        elif torch.isinf(outputs.loss):
            print("🚨 ERROR: Loss is infinite!")
        else:
            print(f"✅ Loss seems normal: {outputs.loss.item():.4f}")

def main():
    try:
        # Run all debugging steps
        train_dataset = debug_dataset()
        debug_data_collator()
        debug_model_forward()
        
        print("\n" + "="*50)
        print("🎯 DIAGNOSIS SUMMARY")
        print("="*50)
        print("Check the output above for:")
        print("1. Are all labels -100? (This causes 0 loss)")
        print("2. Are input_ids and labels properly formatted?")
        print("3. Is the forward pass giving reasonable loss?")
        
    except Exception as e:
        print(f"❌ Error during debugging: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()