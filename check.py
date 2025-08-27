
# def ensure_correct_text_id(json_output, correct_text_id):
#     # 创建副本
#     corrected_output = json_output.copy()
    
#     # 检查和修正textId
#     if "textId" in corrected_output and corrected_output["textId"] != correct_text_id:
#         print(f"⚠️ 修正textId: 从 '{corrected_output['textId']}' 改为 '{correct_text_id}'")
#         corrected_output["textId"] = correct_text_id
#     elif "textId" not in corrected_output:
#         print(f"⚠️ 添加缺失的textId: '{correct_text_id}'")
#         corrected_output["textId"] = correct_text_id
    
#     # 确保eventTags字段存在
#     if "eventTags" not in corrected_output:
#         corrected_output["eventTags"] = []
    
#     return corrected_output

def ensure_correct_text_id(json_output, expected_text_id):
    """
    确保JSON输出中的textId正确
    
    Args:
        json_output: JSON输出字典
        expected_text_id: 期望的textId
        
    Returns:
        修正后的JSON输出
    """
    if not isinstance(json_output, dict):
        return {"textId": expected_text_id, "eventTags": []}
    
    if "textId" in json_output and json_output["textId"] != expected_text_id:
        print(f"⚠️ 修正textId: 从 '{json_output['textId']}' 改为 '{expected_text_id}'")
        json_output["textId"] = expected_text_id
    elif "textId" not in json_output:
        print(f"⚠️ 添加缺失的textId: '{expected_text_id}'")
        json_output["textId"] = expected_text_id
    
    # 确保eventTags字段存在
    if "eventTags" not in json_output:
        json_output["eventTags"] = []
    
    return json_output