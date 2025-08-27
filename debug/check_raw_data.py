#!/usr/bin/env python3
"""
Quick script to check if your raw JSON data has diversity
"""

import json

def check_raw_data():
    train_path = "../data/ccks2022/split_data/train.json"
    
    print("🔍 CHECKING RAW DATA DIVERSITY")
    print("="*50)
    
    try:
        with open(train_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
        
        print(f"Total samples: {len(raw_data)}")
        
        # Check first few samples
        print("\n📝 First 3 samples:")
        for i in range(min(3, len(raw_data))):
            sample = raw_data[i]
            print(f"\nSample {i}:")
            print(f"  textId: {sample.get('textId', 'N/A')}")
            print(f"  text (first 100 chars): {sample.get('text', '')[:100]}...")
            print(f"  eventTags: {sample.get('eventTags', 'N/A')}")
        
        # Check diversity
        unique_text_ids = set()
        unique_texts = set()
        
        for sample in raw_data:
            unique_text_ids.add(sample.get('textId', ''))
            unique_texts.add(sample.get('text', '')[:200])  # First 200 chars
        
        print(f"\n📊 DIVERSITY STATS:")
        print(f"Unique textIds: {len(unique_text_ids)}")
        print(f"Unique text beginnings: {len(unique_texts)}")
        print(f"TextId diversity: {100 * len(unique_text_ids) / len(raw_data):.1f}%")
        print(f"Text diversity: {100 * len(unique_texts) / len(raw_data):.1f}%")
        
        if len(unique_texts) == 1:
            print("🚨 CRITICAL: All texts are identical!")
        elif len(unique_texts) < len(raw_data) * 0.1:
            print("⚠️  WARNING: Very low text diversity")
        else:
            print("✅ Good text diversity in raw data")
            
    except Exception as e:
        print(f"❌ Error reading raw data: {e}")

if __name__ == "__main__":
    check_raw_data()