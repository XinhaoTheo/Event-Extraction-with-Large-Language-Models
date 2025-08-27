#!/usr/bin/env python3
"""
Check if all data samples are identical or just have similar beginnings
"""

from datasets import load_from_disk
import numpy as np
from collections import Counter
import hashlib

def check_data_uniqueness():
    """Check uniqueness of training samples"""
    
    print("🔍 CHECKING DATA SAMPLE UNIQUENESS")
    print("="*60)
    
    # Load dataset
    train_dataset = load_from_disk("cache/train_tokenized")
    print(f"Total dataset size: {len(train_dataset)}")
    
    # Check a reasonable sample size
    sample_size = min(100, len(train_dataset))
    print(f"Checking first {sample_size} samples...")
    
    print("\n" + "="*60)
    print("🔍 DETAILED COMPARISON OF FIRST FEW SAMPLES")
    print("="*60)
    
    # Check first few samples in detail
    for i in range(min(5, sample_size)):
        sample = train_dataset[i]
        print(f"\n--- Sample {i} ---")
        print(f"Input IDs length: {len(sample['input_ids'])}")
        print(f"First 20 tokens: {sample['input_ids'][:20]}")
        print(f"Tokens 100-120: {sample['input_ids'][100:120] if len(sample['input_ids']) > 120 else 'N/A'}")
        print(f"Last 20 tokens: {sample['input_ids'][-20:]}")
        
        # Check if input_ids and labels are identical
        if 'labels' in sample:
            identical = np.array_equal(sample['input_ids'], sample['labels'])
            print(f"Input_ids == Labels: {identical}")
    
    print("\n" + "="*60)
    print("🔍 UNIQUENESS ANALYSIS")
    print("="*60)
    
    # Method 1: Check complete sequence uniqueness using hashes
    unique_hashes = set()
    identical_count = 0
    
    for i in range(sample_size):
        sample = train_dataset[i]
        # Create hash of the full input_ids sequence
        sequence_str = str(sample['input_ids'])
        sequence_hash = hashlib.md5(sequence_str.encode()).hexdigest()
        
        if sequence_hash in unique_hashes:
            identical_count += 1
        else:
            unique_hashes.add(sequence_hash)
    
    unique_sequences = len(unique_hashes)
    duplicate_sequences = identical_count
    
    print(f"Unique sequences: {unique_sequences}")
    print(f"Duplicate sequences: {duplicate_sequences}")
    print(f"Uniqueness percentage: {100 * unique_sequences / sample_size:.1f}%")
    
    # Method 2: Check first N tokens similarity
    print(f"\n🔍 CHECKING PREFIX SIMILARITY")
    print("-"*40)
    
    for prefix_len in [10, 50, 100, 200]:
        prefix_counter = Counter()
        
        for i in range(sample_size):
            sample = train_dataset[i]
            if len(sample['input_ids']) >= prefix_len:
                prefix = tuple(sample['input_ids'][:prefix_len])
                prefix_counter[prefix] += 1
        
        most_common = prefix_counter.most_common(3)
        unique_prefixes = len(prefix_counter)
        
        print(f"First {prefix_len} tokens:")
        print(f"  Unique prefixes: {unique_prefixes}/{sample_size}")
        print(f"  Most common prefix appears: {most_common[0][1]} times" if most_common else "  No data")
        
        if unique_prefixes == 1:
            print(f"  ⚠️  ALL samples have identical first {prefix_len} tokens!")
        elif unique_prefixes < sample_size * 0.1:
            print(f"  ⚠️  Very low diversity in first {prefix_len} tokens")
    
    # Method 3: Find where sequences start to differ
    print(f"\n🔍 FINDING DIVERGENCE POINTS")
    print("-"*40)
    
    if sample_size >= 2:
        reference_sample = train_dataset[0]['input_ids']
        
        for i in range(1, min(10, sample_size)):
            compare_sample = train_dataset[i]['input_ids']
            
            # Find first difference
            min_len = min(len(reference_sample), len(compare_sample))
            divergence_point = None
            
            for pos in range(min_len):
                if reference_sample[pos] != compare_sample[pos]:
                    divergence_point = pos
                    break
            
            if divergence_point is None:
                if len(reference_sample) != len(compare_sample):
                    divergence_point = min_len
                    print(f"Sample 0 vs {i}: Identical until position {min_len}, then length differs")
                else:
                    print(f"Sample 0 vs {i}: Completely identical")
            else:
                print(f"Sample 0 vs {i}: First difference at position {divergence_point}")
                print(f"  Token at {divergence_point}: {reference_sample[divergence_point]} vs {compare_sample[divergence_point]}")
    
    # Method 4: Check input_ids vs labels relationship
    print(f"\n🔍 INPUT_IDS vs LABELS RELATIONSHIP")
    print("-"*40)
    
    identical_input_labels = 0
    different_input_labels = 0
    
    for i in range(sample_size):
        sample = train_dataset[i]
        if 'labels' in sample:
            if np.array_equal(sample['input_ids'], sample['labels']):
                identical_input_labels += 1
            else:
                different_input_labels += 1
                if different_input_labels <= 3:  # Show first few differences
                    # Find first difference
                    for pos in range(min(len(sample['input_ids']), len(sample['labels']))):
                        if sample['input_ids'][pos] != sample['labels'][pos]:
                            print(f"Sample {i}: First diff at pos {pos}: input={sample['input_ids'][pos]}, label={sample['labels'][pos]}")
                            break
    
    print(f"Samples with identical input_ids and labels: {identical_input_labels}")
    print(f"Samples with different input_ids and labels: {different_input_labels}")
    
    if identical_input_labels == sample_size:
        print("⚠️  ALL samples have identical input_ids and labels!")
        print("   This might be normal for causal language modeling")
    
    # Method 5: Overall diagnosis
    print(f"\n" + "="*60)
    print("🎯 DIAGNOSIS")
    print("="*60)
    
    if unique_sequences == 1:
        print("🚨 CRITICAL: All samples are completely identical!")
        print("   This explains the 0.0000 loss - model memorized the single pattern")
    elif unique_sequences < sample_size * 0.1:
        print("⚠️  WARNING: Very low sample diversity")
        print("   This could cause overfitting and explain low loss")
    elif unique_sequences > sample_size * 0.8:
        print("✅ Good sample diversity")
        print("   Data uniqueness is not the cause of 0.0000 loss")
    else:
        print("⚠️  Moderate sample diversity")
        print("   Some repetition present but might be acceptable")
    
    return {
        'total_samples': sample_size,
        'unique_sequences': unique_sequences,
        'duplicate_sequences': duplicate_sequences,
        'uniqueness_percentage': 100 * unique_sequences / sample_size
    }

def main():
    try:
        results = check_data_uniqueness()
        
        print(f"\n📊 SUMMARY STATISTICS:")
        print(f"Total samples checked: {results['total_samples']}")
        print(f"Unique sequences: {results['unique_sequences']}")
        print(f"Uniqueness: {results['uniqueness_percentage']:.1f}%")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()