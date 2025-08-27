import os
import re
import json
import torch
import argparse
import traceback
from transformers import AutoModelForCausalLM, AutoTokenizer

from langchain_huggingface import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.schema import Document as LangchainDocument
from langchain.prompts import PromptTemplate
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import LLMChain
from transformers import pipeline

from recall_enhancement import validate_first_result
from combine_responses import combine_historical_responses
from utils import get_event_type_explanation, format_examples, extract_json_content, extract_qwen_json
from check import ensure_correct_text_id

class FewShotRAG:
    """使用Few-shot示例的RAG系统，整合到现有金融事件提取流程中"""
    
    def __init__(self, model_path, embedding_model_name="moka-ai/m3e-base"):
        """
        初始化RAG系统
        
        Args:
            model_path: 本地LLM模型路径
            embedding_model_name: 向量化模型名称或路径
        """
        self.model_path = model_path
        print(f"加载本地模型: {model_path}")
        
        # 加载语言模型和tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        
        print(f"模型已加载: {self.model.config._name_or_path}")
        print(f"模型设备: {next(self.model.parameters()).device}")
        
        # 设置向量嵌入模型 - 只对文本内容进行向量化
        print(f"初始化嵌入模型: {embedding_model_name}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model_name,
            model_kwargs={'device': 'cuda'}
        )
        
        # 初始化变量
        self.base_template_content = None
        self.vector_store = None
        self.retriever = None
        self.llm_chain = None
        
    def load_and_index_documents(self, json_data_path):
        """
        加载并索引文档，只基于文本内容进行向量化
        
        Args:
            json_data_path: JSON数据集的路径
        """
        print(f"从 {json_data_path} 加载文档")
        
        # 加载文本内容
        with open(json_data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 将数据转换为Document对象
        documents = []
        for item in data:
            text_id = item.get('textId', '')
            text = item.get('text', '')  
            event_tags = item.get('eventTags', [])
            
            if text:
                doc = LangchainDocument(
                    # page_content字段将被用于向量化
                    page_content=text,
                    
                    # metadata字段不会被向量化，但会与向量一起存储用于检索后的参考
                    metadata={
                        "textId": text_id, 
                        "ground_truth": json.dumps(event_tags, ensure_ascii=False)
                    }
                )
                documents.append(doc)
        
        print(f"已加载 {len(documents)} 个文档")
        
        # 创建向量存储
        self.vector_store = FAISS.from_documents(documents, self.embeddings)
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})
        
        print(f"已索引 {len(documents)} 个文档")
        return True
    
    def setup_llm_chain(self, input_template_path="input/input_rag.txt"):
        """
        设置LLM链，使用Few-shot示例提示
        
        Args:
            input_template_path: 输入模板文件路径
        """
        # 读取输入模板
        with open(input_template_path, 'r', encoding='utf-8') as f:
            self.base_template_content = f.read()
        
        # 创建Few-shot RAG提示模板 {{xxx}}是占位符
        template = """
{base_template_content}

===== 参考示例（仅供学习，不需要处理这些示例） =====
{examples}
===== 参考示例结束 =====

===== 待处理的实际输入（ ⚠️ 请只对这段文本进行事件抽取处理 ⚠️ ）=====
'textId': {textId}
'text': {text}
====== 实际输入结束 =======

===== 需要注意的事项=====
{corrections}
===== 需要注意的事项结束 =====

⚠️ 重要：请仅处理「待处理的实际输入」部分的文本，提取事件后输出JSON结果。
请确保：
1. 只处理上面标记的实际输入文本，忽略所有参考示例
2. 输出格式必须是有效的JSON
3. textId必须是: {textId}
4. 不要包含任何解释或评论

现在开始处理输入文本:
"""
        
        prompt = PromptTemplate(
            template=template,
            input_variables=["base_template_content","examples", "textId", "text", "corrections"],
        )
        
        # 创建Hugging Face管道
        pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            max_new_tokens=1024,
            temperature=0.1,
            top_p=0.95,
            repetition_penalty=1.5,
            no_repeat_ngram_size=4,
            do_sample=True,
        )
        llm = HuggingFacePipeline(pipeline=pipe)
        
        # 设置LLM链
        self.llm_chain = LLMChain(llm=llm, prompt=prompt)
        print("LLM链已设置，使用Few-shot示例提示")
        

    def process_with_rag(self, text_id, text, max_retries=2):
        """
        使用RAG流程处理文本，包含混淆事件类型处理
        
        Args:
            text_id: 文本ID
            text: 文本内容
            max_retries: 最大重试次数
            
        Returns:
            处理结果
        """
        print(f"处理文本ID: {text_id}")
        
        historical_response = []
        retry_count = 0
        is_valid = False
        correction_message = None
        confused_types = None

        # 开始处理循环
        while retry_count <= max_retries and not is_valid:
            # 检索相似文档作为Few-shot示例
            retrieved_docs = self.retriever.invoke(text)
            
            ################[DEBUG] 打印检索到的文档信息 ################
            if retry_count == 0:  # 只在第一次尝试时打印
                print("\n--- 检索到的相似文档 ---")
                for i, doc in enumerate(retrieved_docs):
                    print(f"\n文档 {i+1}:")
                    print(f"文本ID: {doc.metadata.get('textId', 'unknown')}")
                    print(f"内容预览: {doc.page_content[:100]}...")  # 只显示前100个字符
                    
                    # 显示ground truth事件标签
                    try:
                        ground_truth = json.loads(doc.metadata.get("ground_truth", "[]"))
                        if ground_truth:
                            print(f"事件标签: {json.dumps(ground_truth, ensure_ascii=False)}")
                    except:
                        pass
                print("------------------------\n")
            ################[DEBUG] 打印检索到的文档信息 ################
            
            # 将检索到的文档格式化为Few-shot示例
            examples = format_examples(retrieved_docs)

            
            # 构建输入
            input_data = {
                "base_template_content": self.base_template_content,
                "examples": examples,
                "textId": text_id,
                "text": text,
                "corrections": ""
            }
            
            # 如果有纠正信息，添加到examples中
            if correction_message and retry_count > 0:
                input_data["corrections"] += f"\n注意: {correction_message}\n\n"
            
            
            # 如果有混淆的事件类型，添加类型解释
            if confused_types and len(confused_types) > 1:
                disambiguation_context = "\n混淆的事件类型解释:\n"
                for confused_type in confused_types:
                    explanation = get_event_type_explanation(confused_type)
                    disambiguation_context += f"- {confused_type}: {explanation}\n"
                input_data["corrections"] += disambiguation_context
            

            # 执行LLM链生成响应
            if retry_count == 0:
                print(f"尝试 #{retry_count + 1}: 生成初始响应...")
                ##############[DEBUG]##################
                # print(f"[DEBUG] 输入数据: {json.dumps(input_data, ensure_ascii=False)}")
                complete_prompt = self.llm_chain.prompt.format(**input_data)
                # print("========= 完整的提示 =========")
                # print(complete_prompt)
                # print("==============================")
                ##############[DEBUG]##################
            else:
                print(f"尝试 #{retry_count + 1}: 使用错误上下文重试...")
            

            # 调用LLM链
            result = self.llm_chain.invoke(input_data)
            print("💀开始💀" * 15)
            print(result)
            print("💀结束💀" * 15)
            response = result.get('text', str(result))
            print("🐑开始🐑" * 15)
            print(response)
            print("🐑结束🐑" * 15)
            
            # 提取JSON输出
            json_output = extract_qwen_json(response, fallback_textId=text_id)
            json_output = ensure_correct_text_id(json_output, text_id)

            # 验证结果
            is_valid, possible_corrections = validate_first_result(json_output, text)
            
            # 处理验证结果 - 这里与您的原始代码保持一致
            if is_valid and possible_corrections and len(possible_corrections) > 1:
                # 这是一个有效的结果，但我们检测到了可能的混淆类型
                print(f"⚠️ 检测到可能混淆的事件类型: {', '.join(possible_corrections)}")
                confused_types = possible_corrections
                is_valid = False  # 强制再次重试以进行澄清
                correction_message = f"您的输出格式正确，但事件类型可能需要进一步澄清。请在以下类型中选择最准确的: {', '.join(confused_types)}"
            elif not is_valid and possible_corrections:
                # 这是一个无效的结果，有可能的纠正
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
        
        # 处理最终结果
        if not is_valid:
            print(f"⚠️ 达到最大重试次数 ({max_retries})，使用最后一次尝试结果")
        
        # 确保所有响应的textId一致
        for i, resp in enumerate(historical_response):
            historical_response[i] = ensure_correct_text_id(resp, text_id)
        
        # 合并历史响应并解决歧义 - 与您的原始代码保持一致
        if len(historical_response) > 1:
            print("📃 historical_response", historical_response)
            print("合并历史响应并解决歧义...")
            combined_result = combine_historical_responses(historical_response, text)
            print(f"合并结果: {json.dumps(combined_result, ensure_ascii=False)}")
            return combined_result
        elif len(historical_response) == 1:
            return historical_response[0]
        else:
            return {"textId": text_id, "eventTags": []}

def main(test_size, max_retries, model_path, data_path, train_data_path, save_dir):
    os.makedirs(f"./{save_dir}", exist_ok=True)
    """主函数"""
    # 初始化RAG系统
    rag_system = FewShotRAG(model_path)
    
    # 加载并索引训练文档
    rag_system.load_and_index_documents(train_data_path)
    
    # 设置LLM链
    rag_system.setup_llm_chain()
    
    # 加载测试数据
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 保存所有测试结果
    outputs = []
    failed_samples = []  # 记录失败的样本
    test_size = min(test_size, len(data))  # 确保不超出数据范围

    import time
    start_time = time.time()
    
    for i in range(test_size):
        print("="*40 + f" 测试 {i+1} / {test_size}" + "="*40)
        try: 
            text_id, text = data[i]['textId'], data[i]['text']
            result = rag_system.process_with_rag(text_id, text, max_retries)
            print("#" * 70)
            print(result)
            outputs.append(result)
            print(f"输出 {i+1}: {json.dumps(result, ensure_ascii=False)}")
        except Exception as e:
            # 捕获并记录错误，但继续处理下一个样本
            print(f"❌ 处理样本 {i+1} 时出错: {str(e)}")
            traceback.print_exc()
            failed_samples.append({
                "index": i,
                "text_id": data[i].get('textId', f"unknown_id_{i}"),
                "error": str(e)
            })
            # 添加一个空结果，保持输出与输入的索引一致
            outputs.append({
                "textId": data[i].get('textId', f"unknown_id_{i}"),
                "eventTags": []
            })
        
        # 简单的进度显示
        elapsed = time.time() - start_time
        avg_time = elapsed / (i + 1)
        remaining = avg_time * (test_size - i - 1)
        print(f"进度: {(i+1)/test_size*100:.1f}%, 预计剩余时间: {remaining/60:.1f}分钟")
        
        # 可选：每10个样本保存一次中间结果
        if (i + 1) % 10 == 0:
            timestamp = int(time.time())
            os.makedirs(f"./{save_dir}/outputs_timestamp", exist_ok=True)
            save_filename = f"./{save_dir}/outputs_timestamp/outputs_rag_interim_{timestamp}.json"
            with open(save_filename, "w", encoding="utf-8") as f:
                json.dump(outputs, f, ensure_ascii=False, indent=2)
            print(f"中间结果已保存到 {save_filename}")
        
    # 保存结果
    os.makedirs(f"{save_dir}/", exist_ok=True)
    with open(f"{save_dir}/outputs_rag.json", "w", encoding="utf-8") as f:
        json.dump(outputs, f, ensure_ascii=False, indent=2)
    
    # print("✅ 完成! JSON输出已保存到 outputs.json")

    # 如果有失败样本，保存失败信息
    if failed_samples:
        with open("output/failed_samples.json", "w", encoding="utf-8") as f:
            json.dump(failed_samples, f, ensure_ascii=False, indent=2)
        print(f"⚠️ {len(failed_samples)} 个样本处理失败，详情已保存到 failed_samples.json")
    
    # 显示完成信息
    total_time = time.time() - start_time
    success_count = test_size - len(failed_samples)
    print(f"\n✅ 完成! 成功处理 {success_count}/{test_size} 个样本 (成功率: {success_count/test_size*100:.1f}%)")
    print(f"总耗时: {total_time/60:.1f}分钟, 平均每样本: {total_time/test_size:.2f}秒")
    print(f"结果已保存到 {save_dir}/outputs_rag.json")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='使用Few-shot RAG的金融领域事件抽取工具')
    parser.add_argument('--test_size', type=int, default=300, help='要处理的样本数量，默认为10')
    parser.add_argument('--max_retries', type=int, default=2, help='最大重试次数，默认为2')
    parser.add_argument('--model_path', type=str, required=True, help="/root/autodl-tmp/Qwen3-8B")
    parser.add_argument('--data_path', type=str, default="/root/ccks2022/split_data/test.json", help='测试数据集路径')
    parser.add_argument('--train_data_path', type=str, default="/root/ccks2022/split_data/train.json", help='训练数据集路径')
    parser.add_argument('--save_dir', type=str, required=True, help='保存路径')
    
    args = parser.parse_args()
    main(test_size=args.test_size, max_retries=args.max_retries, model_path=args.model_path, 
         data_path=args.data_path, train_data_path=args.train_data_path, save_dir=args.save_dir)