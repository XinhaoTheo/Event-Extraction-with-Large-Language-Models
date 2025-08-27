import os
import re
import json
import torch
import argparse  
from transformers import AutoModelForCausalLM, AutoTokenizer

from recall_enhancement import validate_first_result
from combine_responses import combine_historical_responses
from utils import get_event_type_explanation
from check import ensure_correct_text_id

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

def generate_retry_response(
    model, 
    tokenizer, 
    prompt,
    first_failed_output=None,  # Optional: Pass the first failed response for error analysis
    correction_message=None,
    confused_types=None,
    max_new_tokens=2048,
    temperature=0.5,  # Slightly higher for diversity
    retry_mode=True   # Flag to enable retry-specific optimizations
):

    disambiguation_context = ""
    
    # If we have confused types, add disambiguation guidance
    if confused_types and len(confused_types) > 1:
        # Extract the detected event type and company if available
        event_company = ""
        event_type = ""
        if first_failed_output and 'eventTags' in first_failed_output and first_failed_output['eventTags']:
            event_type = first_failed_output['eventTags'][0].get('eventType', '')
            event_company = first_failed_output['eventTags'][0].get('eventCompany', '')
        
        # Create disambiguation guidance
        disambiguation_context = (
            f"\n<|im_start|>disambiguation\n"
            f"检测到您使用了容易混淆的事件类型: '{event_type}' 对于公司 '{event_company}'。\n"
            f"以下是相似但含义不同的事件类型，请仔细区分:\n"
        )
        
        # Add detailed explanation for each confused type
        for confused_type in confused_types:
            explanation = get_event_type_explanation(confused_type)
            disambiguation_context += f"- {confused_type}: {explanation}\n"
            
        # disambiguation_context += (
        #     f"\n请基于原文的上下文和以上说明，确定最准确的事件类型。"
        #     f"原文: {original_text}\n"
        #     f"<|im_end|>\n"
        # )

    error_context = ""
    if first_failed_output:
        error_context = f"\n<|im_start|>error\n 这是上一次的无效输出: {first_failed_output}<|im_end|>"
    if correction_message:
        error_context += f"{correction_message}"
    
    if "deepseek" in model.config._name_or_path.lower() or "qwen" in model.config._name_or_path.lower():
        formatted_prompt = (
            f"<|im_start|>system\n你是一个专门用于金融领域事件抽取的API。"
            f"请纠正以下错误并输出正确的JSON格式的输出.<|im_end|>"
            f"{error_context}"
            f"{disambiguation_context}"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    
        ################[DEBUG] 打印错误纠正信息 ################
        print("-"*30 + " [Debugging Prompt] " + "-"*30)
        debug_prompt = (
            f"<|im_start|>system\n"
            f"请纠正以下错误并输出正确的JSON格式的输出.<|im_end|>"
            f"{error_context}"
            f"{disambiguation_context}"
            f"<|im_start|>user\nprompt<|im_end|>\n"
            f"<|im_start|>assistant\n"
            )
        print(debug_prompt)
        print("-"*30 + " [Debugging Prompt] " + "-"*30)
        ################[DEBUG] 打印错误纠正信息 ################
    else:
        formatted_prompt = prompt

    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=0.9,  # More focused than first attempt
        repetition_penalty=1.2,  # Stronger to avoid repeats
        num_return_sequences=1 if retry_mode else 1,  # Future-proof for multi-sampling
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    for prefix in [formatted_prompt, prompt]:
        response = response.replace(prefix, "").strip()
    
    return response


def extract_json_content(response, fallback_textId="None"):
    match = re.search(r"```json\s*(\{.*?\})\s*```", response, re.DOTALL)
    if match:
        try:
            json_str = match.group(1)
            return json.loads(json_str)
        except json.JSONDecodeError:
            print("⚠️ Invalid JSON format.")
            # Also return fallback here if parsing fails
            return {
                "textId": fallback_textId,
                "eventTags": []
            }
    else:
        print("No JSON found.")
        return {
            "textId": fallback_textId,
            "eventTags": []
        }

def extract_qwen_json(response, fallback_textId="None"):
   # Find all possible JSON objects by tracking brace balance
   for start in range(len(response)):
       if response[start] == '{':
           brace_count = 0
           for i in range(start, len(response)):
               if response[i] == '{':
                   brace_count += 1
               elif response[i] == '}':
                   brace_count -= 1
                   if brace_count == 0:
                       try:
                           return json.loads(response[start:i+1])
                       except:
                           break
   
   return {"textId": fallback_textId, "eventTags": []}

def process_sample(model, tokenizer, text_id, text, prompt_template, max_retries=2):
    """
    处理单个样本的函数，封装了重试和验证逻辑
    
    Args:
        model: 加载的语言模型
        tokenizer: 对应的tokenizer
        text_id: 文本ID
        text: 文本内容
        prompt_template: 提示模板
        max_retries: 最大重试次数
        
    Returns:
        处理结果字典，包含textId和eventTags
    """
    print(f"处理文本ID: {text_id}")
    
    # 构建初始用户输入
    user_input = prompt_template + f"'textId':{text_id}, 'text':{text}"

    historical_response = []
    retry_count = 0
    is_valid = False
    correction_message = None
    confused_types = None

    # 重试循环
    while retry_count <= max_retries and not is_valid:
        try:
            # 生成响应
            if retry_count == 0:
                print(f"尝试 #{retry_count + 1}: 生成初始响应...")
                response = generate_response(model, tokenizer, user_input)
            else:
                print(f"尝试 #{retry_count + 1}: 使用错误上下文重试...")
                # 使用历史响应中的最后一个作为参考
                last_response = historical_response[-1] if historical_response else {}
                response = generate_retry_response(
                    model, tokenizer, user_input, 
                    first_failed_output=last_response,
                    correction_message=correction_message, 
                    confused_types=confused_types
                )
            
            print("💀"* 80)
            print(response)
            print("💀"* 80)
                
            # 解析JSON输出
            json_output = extract_qwen_json(response, fallback_textId=text_id)

            print("💀"* 80)
            print(json_output)
            print("💀"* 80)
            
            # 确保textId正确 - 使用专门的函数保持一致性
            json_output = ensure_correct_text_id(json_output, text_id)
                
            # 验证输出
            is_valid, possible_corrections = validate_first_result(json_output, text)

            # 处理验证结果
            if is_valid and possible_corrections and len(possible_corrections) > 1:
                # 有效结果，但检测到混淆类型
                print(f"⚠️ 检测到可能混淆的事件类型: {', '.join(possible_corrections)}")
                confused_types = possible_corrections
                is_valid = False  # 强制再次重试以进行澄清
                correction_message = f"您的输出格式正确，但事件类型可能需要进一步澄清。请在以下类型中选择最准确的: {', '.join(confused_types)}"
            elif not is_valid and possible_corrections:
                # 无效结果，有可能的纠正
                correction_message = f"检测到您输出的事件类型可能不准确。您或许想要使用以下类型之一：{', '.join(possible_corrections)}"
                confused_types = possible_corrections if len(possible_corrections) > 1 else None
            

            # 处理当前尝试的结果
            if is_valid:
                print(f"✅ 尝试 #{retry_count + 1} 成功!")
                historical_response.append(json_output)
            else:
                print(f"❌ 尝试 #{retry_count + 1} 失败: {json.dumps(json_output, ensure_ascii=False)}")
                historical_response.append(json_output)
                retry_count += 1
                
        except Exception as e:
            print(f"❌ 尝试 #{retry_count + 1} 出现异常: {str(e)}")
            # 创建一个默认的错误响应
            error_response = {"textId": text_id, "eventTags": [], "error": str(e)}
            historical_response.append(error_response)
            retry_count += 1
            
            if retry_count > max_retries:
                break
    
    # 处理最终结果
    if not is_valid:
        print(f"⚠️ 达到最大重试次数 ({max_retries})，使用最后一次尝试结果")
    
    # 确保所有响应的textId一致
    for i, resp in enumerate(historical_response):
        historical_response[i] = ensure_correct_text_id(resp, text_id)
    
    # 合并历史响应并解决歧义
    if len(historical_response) > 1:
        print("📃 合并历史响应并解决歧义...")
        print(f"historical_response: {historical_response}")
        combined_result = combine_historical_responses(historical_response, text)
        print(f"合并结果: {json.dumps(combined_result, ensure_ascii=False)}")
        return combined_result
    elif len(historical_response) == 1:
        return historical_response[0]
    else:
        # 如果没有任何响应，返回默认结果
        return {"textId": text_id, "eventTags": []}


def main(test_size, max_retries, model_path, test_data_path=None, save_dir=None):
    """
    优化后的主函数，包含错误处理和中间结果保存
    
    Args:
        test_size: 要处理的样本数量
        max_retries: 最大重试次数
        model_path: 模型路径
        test_data_path: 测试数据路径，默认为None使用硬编码路径
    """
    import time
    import os
    
    # 记录开始时间
    start_time = time.time()
    
    # 加载模型（只加载一次）
    print(f"加载模型: {model_path}")
    model, tokenizer = load_model(model_path)
    
    # 加载测试数据
    if test_data_path is None:
        test_data_path = "/home/tanxinhao/ccks2022/split_data/test.json"
    
    print(f"加载测试数据: {test_data_path}")
    with open(test_data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 加载提示模板
    print("加载提示模板")
    with open("input/input.txt", "r", encoding="utf-8") as f:
        prompt_template = f.read()
    
    # 初始化结果列表和失败记录
    outputs = []
    failed_samples = []
    
    # 确保输出目录存在
    os.makedirs("output", exist_ok=True)
    
    # 限制测试大小不超过数据长度
    test_size = min(test_size, len(data))
    print(f"将处理 {test_size} 个样本")
    
    # 处理每个样本
    for i in range(test_size):
        sample_start_time = time.time()
        print("="*40 + f" 测试 {i+1} / {test_size}" + "="*40)
        
        try:
            # 获取当前样本
            text_id, text = data[i]['textId'], data[i]['text']
            
            # 处理样本
            result = process_sample(model, tokenizer, text_id, text, prompt_template, max_retries)
            
            # 添加结果
            outputs.append(result)
            
            # 显示结果
            print(f"输出 {i+1}: {json.dumps(result, ensure_ascii=False)[:500]}..." if len(json.dumps(result, ensure_ascii=False)) > 500 else json.dumps(result, ensure_ascii=False))
            
        except Exception as e:
            # 捕获并记录错误，但继续处理下一个样本
            print(f"❌ 处理样本 {i+1} 时出错: {str(e)}")
            failed_samples.append({
                "index": i,
                "text_id": data[i].get('textId', f"unknown_id_{i}"),
                "error": str(e)
            })
            # 添加空结果，保持索引一致性
            outputs.append({
                "textId": data[i].get('textId', f"unknown_id_{i}"),
                "eventTags": []
            })
        
        # 计算进度和估计剩余时间
        sample_time = time.time() - sample_start_time
        elapsed = time.time() - start_time
        avg_time = elapsed / (i + 1)
        remaining = avg_time * (test_size - i - 1)
        
        print(f"样本 {i+1} 处理用时: {sample_time:.2f}秒")
        print(f"进度: {(i+1)/test_size*100:.1f}%, 预计剩余时间: {remaining/60:.1f}分钟")
        
        # 每10个样本保存一次中间结果
        if (i + 1) % 10 == 0 or (i + 1) == test_size:
            interim_filename = f"output/{save_dir}/interim/outputs_interim_{i+1}.json"
            with open(interim_filename, "w", encoding="utf-8") as f:
                json.dump(outputs, f, ensure_ascii=False, indent=2)
            print(f"中间结果已保存到 {interim_filename}")
    
    # 保存最终结果
    os.makedirs(save_dir, exist_ok=True)
    with open(save_dir + "/outputs.json", "w", encoding="utf-8") as f:
        json.dump(outputs, f, ensure_ascii=False, indent=2)
    
    # 如果有失败样本，保存失败信息
    if failed_samples:
        with open(save_dir+"/failed_samples.json", "w", encoding="utf-8") as f:
            json.dump(failed_samples, f, ensure_ascii=False, indent=2)
        print(f"⚠️ {len(failed_samples)} 个样本处理失败，详情已保存到 failed_samples.json")
    
    # 显示完成信息
    total_time = time.time() - start_time
    success_count = test_size - len(failed_samples)
    
    print("\n" + "="*40 + " 处理完成 " + "="*40)
    print(f"成功处理: {success_count}/{test_size} 个样本 (成功率: {success_count/test_size*100:.1f}%)")
    print(f"总耗时: {total_time/60:.1f}分钟, 平均每样本: {total_time/test_size:.2f}秒")
    print(f"✅ Done! JSON输出已保存到 {save_dir}/outputs.json")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='金融领域事件抽取工具')
    parser.add_argument('--test_size', type=int, default=300, help='要处理的样本数量，默认为1440')
    parser.add_argument('--max_retries', type=int, default=2, help='最大重试次数，默认为2')
    parser.add_argument('--model_path', type=str, default="/local_home/tanxinhao/Qwen3-8B", help='模型路径')
    parser.add_argument('--test_data_path', type=str, default="/home/tanxinhao/ccks2022/split_data/test.json", help='测试数据路径')
    parser.add_argument('--save_dir', type=str, required=True , help='/home/tanxinhao/output')
    
    args = parser.parse_args()
    main(
        test_size=args.test_size, 
        max_retries=args.max_retries, 
        model_path=args.model_path,
        test_data_path=args.test_data_path,
        save_dir=args.save_dir
    )