import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
import re
from typing import List, Dict, Any
import pandas as pd

class QwenModelTester:
    """Simple tester for Qwen2.5-3B model to inspect event extraction results"""
    
    def __init__(self, model_path: str, device: str = "auto"):
        """
        Initialize the model tester
        
        Args:
            model_path: Path to your Qwen2.5-3B model (local path or HuggingFace model name)
            device: Device to use ("auto", "cuda", "cpu")
        """
        print(f"🔄 Loading Qwen2.5-3B model from: {model_path}")
        
        # Determine device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        print(f"📱 Using device: {self.device}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, 
            trust_remote_code=True,
            padding_side="left"  # Important for generation
        )
        
        # Set pad token if not exists
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
            trust_remote_code=True
        )
        
        if self.device == "cpu":
            self.model = self.model.to(self.device)
        
        self.model.eval()
        print("✅ Model loaded successfully!")
    
    def format_prompt(self, text_id: str, text: str, prompt_template: str = None) -> str:
        """
        Format the prompt using Qwen2.5 chat template
        
        Args:
            text_id: Text identifier
            text: Text content to analyze
            prompt_template: Optional custom template
        """
        with open("input/input.txt", "r", encoding="utf-8") as f:
            prompt_template = f.read()
        
        user_content = f"{prompt_template}\n\n'textId': {text_id}\n'text': {text}"
        
        # Format using Qwen2.5 chat template
        messages = [
            {"role": "user", "content": user_content}
        ]
        
        formatted_prompt = self.tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        return formatted_prompt
    
    def generate_response(self, prompt: str, max_new_tokens: int = 2048, 
                         temperature: float = 0.3, top_p: float = 0.95) -> str:
        """
        Generate response from the model
        
        Args:
            prompt: Formatted prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode only the new tokens (excluding input)
        response = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:], 
            skip_special_tokens=True
        )
        
        return response.strip()
    
    def extract_json_from_response(self, response: str, fallback_text_id: str = None) -> Dict[str, Any]:
        """
        Extract JSON from model response
        
        Args:
            response: Raw model response
            fallback_text_id: Fallback text ID if extraction fails
        """
        # Try to find JSON content
        json_patterns = [
            r'\{[^{}]*"textId"[^{}]*\}',  # Simple JSON
            r'\{.*?"eventTags".*?\}',     # JSON with eventTags
            r'\{.*?\}',                   # Any JSON-like structure
        ]
        
        for pattern in json_patterns:
            matches = re.findall(pattern, response, re.DOTALL)
            for match in matches:
                try:
                    # Clean up the match
                    cleaned = match.strip()
                    if not cleaned.endswith('}'):
                        cleaned += '}'
                    
                    # Try to parse JSON
                    json_data = json.loads(cleaned)
                    
                    # Ensure required fields
                    if "textId" not in json_data:
                        json_data["textId"] = fallback_text_id or "unknown"
                    if "eventTags" not in json_data:
                        json_data["eventTags"] = []
                    
                    return json_data
                    
                except json.JSONDecodeError:
                    continue
        
        # Fallback: create empty structure
        return {
            "textId": fallback_text_id or "unknown",
            "eventTags": [],
            "raw_response": response,
            "parsing_failed": True
        }
    
    def test_single_sample(self, text_id: str, text: str, prompt_template: str = None, 
                          verbose: bool = True) -> Dict[str, Any]:
        """
        Test a single text sample
        
        Args:
            text_id: Text identifier
            text: Text content
            prompt_template: Optional custom prompt template
            verbose: Whether to print detailed output
        """
        if verbose:
            print(f"\n{'='*60}")
            print(f"🧪 Testing Sample: {text_id}")
            print(f"📝 Text: {text[:200]}..." if len(text) > 200 else f"📝 Text: {text}")
        
        # Format prompt
        formatted_prompt = self.format_prompt(text_id, text, prompt_template)
        
        if verbose:
            print(f"\n📤 Formatted Prompt:")
            print(f"{formatted_prompt}")
            print(f"\n{'='*60}")
        
        # Generate response
        response = self.generate_response(formatted_prompt)
        print(response)
        
        if verbose:
            print(f"🤖 Raw Response:")
            print(f"{response}")
            print(f"\n{'='*60}")
        
        # Extract JSON
        extracted_json = self.extract_json_from_response(response, text_id)
        
        if verbose:
            print(f"📊 Extracted JSON:")
            print(json.dumps(extracted_json, ensure_ascii=False, indent=2))
            
            # Check for issues
            if extracted_json.get("parsing_failed"):
                print("❌ JSON parsing failed!")
            elif not extracted_json.get("eventTags"):
                print("⚠️ No events extracted")
            else:
                print(f"✅ Extracted {len(extracted_json['eventTags'])} events")
        
        return {
            "text_id": text_id,
            "text": text,
            "formatted_prompt": formatted_prompt,
            "raw_response": response,
            "extracted_json": extracted_json
        }
    
    def test_from_dataset(self, dataset_path: str, num_samples: int = 5, 
                         start_idx: int = 0) -> List[Dict[str, Any]]:
        """
        Test multiple samples from your training dataset
        
        Args:
            dataset_path: Path to your dataset file (JSON or JSONL)
            num_samples: Number of samples to test
            start_idx: Starting index in dataset
        """
        print(f"📂 Loading dataset from: {dataset_path}")
        
        # Load dataset
        if dataset_path.endswith('.jsonl'):
            with open(dataset_path, 'r', encoding='utf-8') as f:
                dataset = [json.loads(line) for line in f]
        elif dataset_path.endswith('.json'):
            with open(dataset_path, 'r', encoding='utf-8') as f:
                dataset = json.load(f)
        else:
            raise ValueError("Dataset must be .json or .jsonl file")
        
        print(f"📊 Dataset loaded: {len(dataset)} samples")
        
        # Test samples
        results = []
        end_idx = min(start_idx + num_samples, len(dataset))
        
        for i in range(start_idx, end_idx):
            sample = dataset[i]
            
            # Extract text_id and text from sample
            # Adjust these field names based on your dataset structure
            text_id = sample.get('textId', sample.get('id', f'sample_{i}'))
            text = sample.get('text', sample.get('content', ''))
            
            if not text:
                print(f"⚠️ Skipping sample {i}: no text found")
                continue
            
            result = self.test_single_sample(text_id, text, verbose=True)
            results.append(result)
            
            print(f"\n{'🔸' * 20} Sample {i+1}/{num_samples} Complete {'🔸' * 20}\n")
        
        return results
    
    def compare_with_ground_truth(self, results: List[Dict], dataset_path: str):
        """
        Compare extraction results with ground truth (if available)
        
        Args:
            results: Results from test_from_dataset
            dataset_path: Path to dataset with ground truth
        """
        print("\n📋 Ground Truth Comparison:")
        
        # Load ground truth
        if dataset_path.endswith('.jsonl'):
            with open(dataset_path, 'r', encoding='utf-8') as f:
                ground_truth = [json.loads(line) for line in f]
        else:
            with open(dataset_path, 'r', encoding='utf-8') as f:
                ground_truth = json.load(f)
        
        comparison_results = []
        
        for i, result in enumerate(results):
            if i < len(ground_truth):
                gt_sample = ground_truth[i]
                gt_events = gt_sample.get('eventTags', gt_sample.get('events', []))
                predicted_events = result['extracted_json'].get('eventTags', [])
                
                print(f"\n--- Sample {i+1} Comparison ---")
                print(f"Ground Truth Events: {len(gt_events)}")
                print(f"Predicted Events: {len(predicted_events)}")
                
                if gt_events:
                    print("Ground Truth:")
                    for event in gt_events:
                        print(f"  - {event}")
                
                if predicted_events:
                    print("Predicted:")
                    for event in predicted_events:
                        print(f"  - {event}")
                
                comparison_results.append({
                    'sample_id': result['text_id'],
                    'gt_count': len(gt_events),
                    'pred_count': len(predicted_events),
                    'gt_events': gt_events,
                    'pred_events': predicted_events
                })
        
        return comparison_results


def main():
    """Example usage"""
    # Initialize tester
    # Replace with your model path
    model_path = "Qwen/Qwen2.5-3B-Instruct"  # or your local path
    
    tester = QwenModelTester(model_path)
    
    # Test single sample
    sample_text = """
    腾讯控股发布2024年第三季度财报，营收1546.25亿元，同比增长8%。
    公司宣布将投资50亿元用于AI技术研发，预计明年上半年完成相关项目部署。
    """
    
    result = tester.test_single_sample("test_001", sample_text)
    
    # Test from dataset (uncomment if you have a dataset file)
    # results = tester.test_from_dataset("your_dataset.jsonl", num_samples=3)
    # comparison = tester.compare_with_ground_truth(results, "your_dataset.jsonl")


if __name__ == "__main__":
    main()