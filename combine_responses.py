# Enhanced historical response combination with confused event types handling
import json
import copy

from utils import get_confused_group, EVENT_TYPES, LOW_FREQ_EVENT_TYPES
from recall_enhancement import find_possible_corrections

def combine_historical_responses(historical_responses, text, valid_event_types=EVENT_TYPES):
    """
    合并多个历史响应，解决歧义，提高事件抽取的准确性
    增加对无效事件类型的纠正功能
    
    Args:
        historical_responses: 来自之前尝试的JSON响应列表
        text: 原始文本
        valid_event_types: 有效的事件类型列表
        
    Returns:
        合并后的JSON,解决了歧义问题
    """
    if not historical_responses:
        return {}
    
    if len(historical_responses) == 1:
        return historical_responses[0]
    
    # 以最新的响应为基础
    combined_result = copy.deepcopy(historical_responses[-1])
    
    # 创建一个 (事件类型, 事件公司) 对到事件的映射
    # 这样可以处理相同事件类型下有多个不同公司的情况
    event_map = {}
    event_type_corrections = {}  # 存储无效类型的纠正映射
    
    # 首先检查是否有需要纠正的事件类型
    for resp in historical_responses:
        for event in resp.get("eventTags", []):
            event_type = event.get("eventType")
            
            # 检查事件类型是否有效，如果无效则尝试纠正
            if event_type not in valid_event_types:
                possible_corrections = find_possible_corrections(event_type, valid_event_types)
                if possible_corrections:
                    # 存储此无效类型与可能的纠正之间的映射
                    event_type_corrections[event_type] = possible_corrections[0]
                    print(f"⚠️ 发现无效事件类型: {event_type}, 纠正为: {possible_corrections[0]}")
    
    # 现在处理所有事件，应用纠正
    event_map = {}  # 存储唯一的(事件类型,事件公司)对

    for resp in historical_responses:
        for event in resp.get("eventTags", []):
            original_event_type = event.get("eventType")
            # 如果有纠正，使用纠正后的类型
            event_type = event_type_corrections.get(original_event_type, original_event_type)
            event_company = event.get("eventCompany", "")
            event_key = (event_type, event_company)
            
            # 克隆事件并更新类型
            corrected_event = copy.deepcopy(event)
            corrected_event["eventType"] = event_type
            
            # 直接存储唯一的事件，不需要列表
            if event_key not in event_map:
                event_map[event_key] = []
            event_map[event_key].append(corrected_event)
    
    print(f"⚠️ Event Map: {event_map}")
    
    # 解决事件类型和事件主体的冲突
    resolved_events = []
    
    # 防止在迭代期间修改字典: 转换为列表后再迭代
    event_keys = list(event_map.keys())
    
    for event_key in event_keys:
        event_versions = event_map[event_key]
        event_type, event_company = event_key
        
        if len(event_versions) > 1:
            # 检查是否是混淆的事件类型
            confused_group = get_confused_group(event_type)
            
            if confused_group and len(confused_group) > 1:
                # 收集同一公司不同混淆类型的事件
                related_events = []
                to_remove = []  # 存储需要移除的键，而不是立即移除
                
                for resp in historical_responses:
                    for e in resp.get("eventTags", []):
                        e_type = e.get("eventType")
                        e_company = e.get("eventCompany", "")
                        
                        # 如果类型在混淆组且是同一公司
                        if e_type in confused_group and e_company == event_company:
                            related_events.append(e)
                            
                            # 标记其他混淆类型的键，以便之后移除
                            if e_type != event_type:
                                confused_key = (e_type, e_company)
                                if confused_key in event_map:
                                    to_remove.append(confused_key)
                
                # 在循环外移除标记的键
                for key in to_remove:
                    if key in event_map:  # 再次检查键是否存在
                        event_map.pop(key)
                
                # 统计每种混淆类型的出现次数
                type_counts = {}
                for e in related_events:
                    e_type = e.get("eventType")
                    type_counts[e_type] = type_counts.get(e_type, 0) + 1
                
                # 选择出现最多的类型
                if type_counts:
                    most_common_type = max(type_counts.items(), key=lambda x: x[1])[0]
                    
                    # 找到具有这个类型的事件
                    best_event = next((e for e in related_events if e.get("eventType") == most_common_type), None)
                    
                    if best_event:
                        resolved_events.append(best_event)
                        continue
            
            # 默认行为：选择置信度最高的版本
            best_event = max(event_versions, key=lambda x: event_confidence_score(x))
            resolved_events.append(best_event)
        else:
            resolved_events.append(event_versions[0])

    # 过滤掉事件类型不在有效列表中的事件
    filtered_events = []
    for event in resolved_events:
        event_type = event.get("eventType", "")
        if event_type in valid_event_types:
            filtered_events.append(event)
        else:
            print(f"⚠️ 删除无效事件类型: {event_type}")

    # 使用过滤后的事件列表
    resolved_events = filtered_events
    
    # 更新合并结果
    combined_result["eventTags"] = resolved_events
    
    # 检查是否有低频事件类型（16个关注的事件类型）
    low_freq_event_types = LOW_FREQ_EVENT_TYPES
    
    # 特别处理低频事件类型，提高其权重
    combined_events = combined_result.get("eventTags", [])
    detected_event_keys = {(event.get("eventType"), event.get("eventCompany", "")) for event in combined_events}
    
    # 检查是否需要重新评估文本中可能存在的低频事件
    for resp in historical_responses:
        for event in resp.get("eventTags", []):
            original_event_type = event.get("eventType")
            # 应用纠正
            event_type = event_type_corrections.get(original_event_type, original_event_type)
            event_company = event.get("eventCompany", "")
            event_key = (event_type, event_company)
            
            # 如果是低频事件类型且尚未包含在结果中
            if event_type in low_freq_event_types and event_key not in detected_event_keys:
                print(f"Detected Low Frequency Events: {event_type}，公司: {event_company}")
                # 创建纠正后的事件
                corrected_event = copy.deepcopy(event)
                corrected_event["eventType"] = event_type
                combined_events.append(corrected_event)
                detected_event_keys.add(event_key)
    
    # 验证每个事件的事件主体公司是否在文本中
    validated_events = []
    for event in combined_events:
        company = event.get("eventCompany", "")
        if company and company in text:
            validated_events.append(event)
        elif not company:  # 如果没有公司名，也保留
            validated_events.append(event)
    
    combined_result["eventTags"] = validated_events
    
    # 确保textId一致性
    for resp in historical_responses:
        if "textId" in resp:
            combined_result["textId"] = resp["textId"]
            break
    
    return combined_result

def event_confidence_score(event):
    """
    Calculate a confidence score for an event based on completeness and source.
    
    Args:
        event: The event to score
        
    Returns:
        int: A numeric score, higher is better
    """
    score = 0
    
    # Basic completeness scoring
    if event.get("eventType"):
        score += 3
    if event.get("eventCompany"):
        score += 2
    
    # Additional attributes increase confidence
    if "confidence" in event:
        try:
            score += float(event.get("confidence", 0))
        except (ValueError, TypeError):
            pass
            
    # Source-based boosting
    if event.get("source") == "final_retry":
        score += 1  # Slightly favor final retry results
            
    return score