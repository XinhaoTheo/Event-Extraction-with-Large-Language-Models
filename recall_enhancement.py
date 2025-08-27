import json
import copy

from utils import EVENT_TYPES, LOW_FREQ_EVENT_TYPES, get_confused_group


def validate_first_result(response, text, valid_event_types=EVENT_TYPES):
    """
    严格验证响应,并返回可能的混淆事件类型组。在以下情况返回False:
    - 无效的JSON(如果输入是字符串)
    - 缺少eventTags
    - 任何事件缺少eventType或eventCompany
    - 必填字段中有空字符串
    - eventType不在预定义的173个有效事件类型列表中
    - eventCompany不在原文中出现
    """
    if not isinstance(response, dict):
        print("❌ 无效的响应格式：不是字典")
        return False, []

    if 'eventTags' not in response or not isinstance(response['eventTags'], list) or not response['eventTags']:
        print("❌ 缺少或无效的eventTags")
        return False, []

    for event in response['eventTags']:
        if not isinstance(event, dict):
            print("❌ 不是有效的事件字典")
            return False, []
            
        if not event.get('eventType') or not event.get('eventCompany'):
            print("❌ 缺少eventType或eventCompany")
            return False, []
            
        if not isinstance(event['eventType'], str) or not isinstance(event['eventCompany'], str):
            print("❌ eventType或eventCompany不是字符串")
            return False, []
            
        if not event['eventType'].strip() or not event['eventCompany'].strip():
            print("❌ eventType或eventCompany是空字符串")
            return False, []
        
        # 检查事件类型是否在预定义列表中
        if event['eventType'] not in valid_event_types:
            # 首先尝试找到可能的纠正
            possible_corrections = find_possible_corrections(event['eventType'], valid_event_types)
            
            # 然后检查是否与易混淆组有关
            confused_groups = []
            for correction in possible_corrections:
                confused_group = get_confused_group(correction)
                if confused_group and confused_group not in confused_groups:
                    confused_groups.append(confused_group)
            
            # 扁平化混淆组列表
            flattened_confused_types = []
            for group in confused_groups:
                flattened_confused_types.extend(group)
                
            # 合并所有可能的纠正，优先考虑混淆组
            all_corrections = list(set(flattened_confused_types + possible_corrections))
            
            if all_corrections:
                print(f"❌ 无效的事件类型: {event['eventType']}, 可能应为: {', '.join(all_corrections[:3])}")
            else:
                print(f"❌ 无效的事件类型: {event['eventType']}")
            return False, all_corrections[:5]  # 限制返回数量，避免太多的纠正
                
        # 检查公司名称是否在原文中出现
        if event['eventCompany'] not in text:
            print(f"❌ 公司名称 '{event['eventCompany']}' 未在原文中出现")
            return False, []
        
        # 对于有效的事件类型，检查是否属于易混淆组
        confused_group = get_confused_group(event['eventType'])
        if confused_group and len(confused_group) > 1:
            # 如果属于易混淆组，返回整个组作为建议，让LLM再次判断
            print(f"⚠️ 检测到可能混淆的事件类型: {event['eventType']}")
            print(f"⚠️ 相关易混淆类型: {', '.join([t for t in confused_group if t != event['eventType']])}")
            return True, confused_group  # 即使是有效的，也返回混淆组以供进一步确认

    return True, []  # 没有易混淆的事件类型



def find_possible_corrections(invalid_event_type, valid_event_types):
    """
    使用多种方法检查无效事件类型与有效事件类型的关系，
    包括子字符串匹配、编辑距离和关键词匹配
    
    Args:
        invalid_event_type (str): 无效的事件类型
        valid_event_types (list): 有效的事件类型列表
        
    Returns:
        list: 可能的正确事件类型列表，按相关性排序
    """
    possible_corrections = []
    
    # 1. 子字符串匹配
    substring_matches = []
    for valid_type in valid_event_types:
        if invalid_event_type in valid_type:
            substring_matches.append(valid_type)
    
    # 2. 编辑距离匹配
    try:
        import Levenshtein
        edit_distance_matches = []
        for valid_type in valid_event_types:
            # 计算编辑距离
            distance = Levenshtein.distance(invalid_event_type, valid_type)
            # 如果距离小于无效类型长度的一半，可能是相关的
            if distance < len(invalid_event_type) / 2:
                edit_distance_matches.append((valid_type, distance))
        
        # 按距离排序
        edit_distance_matches.sort(key=lambda x: x[1])
        edit_distance_matches = [match[0] for match in edit_distance_matches[:3]]
    except ImportError:
        edit_distance_matches = []
    
    # 3. 关键词匹配
    words_in_invalid = set(invalid_event_type.split())
    keyword_matches = []
    for valid_type in valid_event_types:
        words_in_valid = set(valid_type.split())
        # 计算重叠的词数
        overlap = len(words_in_invalid.intersection(words_in_valid))
        if overlap > 0:
            keyword_matches.append((valid_type, overlap))
    
    # 按重叠词数排序
    keyword_matches.sort(key=lambda x: x[1], reverse=True)
    keyword_matches = [match[0] for match in keyword_matches[:3]]
    
    # 合并结果，优先级：子字符串 > 编辑距离 > 关键词
    all_corrections = substring_matches + [m for m in edit_distance_matches if m not in substring_matches]
    all_corrections = all_corrections + [m for m in keyword_matches if m not in all_corrections]
    
    return all_corrections[:5]  # 返回最多5个建议



# def combine_historical_responses(historical_responses, text, valid_event_types=EVENT_TYPES):
#     """
#     合并多个历史响应，解决歧义，提高事件抽取的准确性
#     增加对无效事件类型的纠正功能
    
#     Args:
#         historical_responses: 来自之前尝试的JSON响应列表
#         text: 原始文本
#         valid_event_types: 有效的事件类型列表
        
#     Returns:
#         合并后的JSON,解决了歧义问题
#     """
#     if not historical_responses:
#         return {}
    
#     if len(historical_responses) == 1:
#         return historical_responses[0]
    
#     # 以最新的响应为基础
#     combined_result = copy.deepcopy(historical_responses[-1])
    
#     # 创建一个 (事件类型, 事件公司) 对到事件的映射
#     # 这样可以处理相同事件类型下有多个不同公司的情况
#     event_map = {}
#     event_type_corrections = {}  # 存储无效类型的纠正映射
    
#     # 首先检查是否有需要纠正的事件类型
#     for resp in historical_responses:
#         for event in resp.get("eventTags", []):
#             event_type = event.get("eventType")
            
#             # 检查事件类型是否有效，如果无效则尝试纠正
#             if event_type not in valid_event_types:
#                 possible_corrections = find_possible_corrections(event_type, valid_event_types)
#                 if possible_corrections:
#                     # 存储此无效类型与可能的纠正之间的映射
#                     event_type_corrections[event_type] = possible_corrections[0]
#                     print(f"⚠️ 发现无效事件类型: {event_type}, 纠正为: {possible_corrections[0]}")
    
#     # 现在处理所有事件，应用纠正
#     event_map = {}  # 存储唯一的(事件类型,事件公司)对

#     for resp in historical_responses:
#         for event in resp.get("eventTags", []):
#             original_event_type = event.get("eventType")
#             # 如果有纠正，使用纠正后的类型
#             event_type = event_type_corrections.get(original_event_type, original_event_type)
#             event_company = event.get("eventCompany", "")
#             event_key = (event_type, event_company)
            
#             # 如果这个(事件类型,事件公司)对已经存在，跳过
#             # if event_key in event_map:
#             #     continue
                
#             # 克隆事件并更新类型
#             corrected_event = copy.deepcopy(event)
#             corrected_event["eventType"] = event_type
            
#             # 直接存储唯一的事件，不需要列表
#             if event_key not in event_map:
#                 event_map[event_key] = []
#             event_map[event_key].append(corrected_event)
    
#     print(f"⚠️ Event Map: {event_map}")
    
#     # 解决事件类型和事件主体的冲突
#     resolved_events = []
#     # resolved_events = list(event_map.values())
#     for event_key, event_versions in event_map.items():
#         if len(event_versions) > 1:
#             # 对于同一(事件类型,公司)的多个版本，选择置信度最高的版本
#             best_event = max(event_versions, key=lambda x: event_confidence_score(x))
#             resolved_events.append(best_event)
#         else:
#             resolved_events.append(event_versions[0])

#     # 过滤掉事件类型不在有效列表中的事件
#     filtered_events = []
#     for event in resolved_events:
#         event_type = event.get("eventType", "")
#         if event_type in valid_event_types:
#             filtered_events.append(event)
#         else:
#             print(f"⚠️ 删除无效事件类型: {event_type}")

#     # 使用过滤后的事件列表
#     resolved_events = filtered_events
    
#     # 更新合并结果
#     combined_result["eventTags"] = resolved_events
    
#     # 检查是否有低频事件类型（16个关注的事件类型）
#     low_freq_event_types = LOW_FREQ_EVENT_TYPES
    
#     # 特别处理低频事件类型，提高其权重
#     combined_events = combined_result.get("eventTags", [])
#     detected_event_keys = {(event.get("eventType"), event.get("eventCompany", "")) for event in combined_events}
    
#     # 检查是否需要重新评估文本中可能存在的低频事件
#     for resp in historical_responses:
#         for event in resp.get("eventTags", []):
#             original_event_type = event.get("eventType")
#             # 应用纠正
#             event_type = event_type_corrections.get(original_event_type, original_event_type)
#             event_company = event.get("eventCompany", "")
#             event_key = (event_type, event_company)
            
#             # 如果是低频事件类型且尚未包含在结果中
#             if event_type in low_freq_event_types and event_key not in detected_event_keys:
#                 print(f"Detected Low Frequency Events: {event_type}，公司: {event_company}")
#                 # 创建纠正后的事件
#                 corrected_event = copy.deepcopy(event)
#                 corrected_event["eventType"] = event_type
#                 combined_events.append(corrected_event)
#                 detected_event_keys.add(event_key)
    
#     # 验证每个事件的事件主体公司是否在文本中
#     validated_events = []
#     for event in combined_events:
#         company = event.get("eventCompany", "")
#         if company and company in text:
#             validated_events.append(event)
#         elif not company:  # 如果没有公司名，也保留
#             validated_events.append(event)
    
#     combined_result["eventTags"] = validated_events
    
#     # 确保textId一致性
#     for resp in historical_responses:
#         if "textId" in resp:
#             combined_result["textId"] = resp["textId"]
#             break
    
#     return combined_result

# def event_confidence_score(event, original_event_type=None):
#     score = 0
    
#     # 基础分数
#     if event.get("eventType"):
#         score += 3
#     if event.get("eventCompany"):
#         score += 2
        
#     # 如果是直接输出正确事件类型，而不是经过纠正的，给予奖励
#     if original_event_type and event.get("eventType") == original_event_type:
#         score += 1
    
#     return score