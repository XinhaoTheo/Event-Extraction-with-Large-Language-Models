import json
import re


EVENT_TYPES = [
    "上市", "上市前融资", "与其他机构合作", "业务/资产重组", "交易异常", 
    "产品亏损", "产品召回", "产品虚假宣传", "产品质量问题", "产品违约/不足额兑付", 
    "企业被问询约谈审查", "体制变化", "促销活动", "保留意见", "保费份额变化", 
    "信息泄露", "债务展期", "债务融资失败", "债务违约", "债务重组", 
    "停产停业", "停止批准增设分支机构", "停止接受新业务", "偷税漏税", "偿付能力不足", 
    "公司停牌", "公司摘帽", "公司权益分派", "公司注销", "公司涉及传销", 
    "公司涉及黄赌毒", "公司违规关联交易", "公司退市", "公布评级结果", "关闭分支机构", 
    "其他投资活动", "其他经营不善", "内幕交易", "出具虚假证明", "分支机构被警方调查", 
    "发债利率高于同类", "发布新产品/功能/服务", "发布新产品延期", "发放贷款出现坏账", "发行债券", 
    "合资", "吊销业务许可或执照", "吊销资质牌照", "同业负债比例上升", "否定意见", 
    "员工罢工示威", "在当地投资", "在当地撤资", "基层员工流失", "外部信用评级上调", 
    "外部信用评级下调", "大量投诉", "存款增速减少", "定价下降", "实际控制人变更", 
    "实际控制人失联/死亡", "实际控制人涉嫌违法", "实际控制人涉诉仲裁", "实际控制人违规", "审计师辞任", 
    "客户管理不善", "履行连带担保责任", "市值上升", "市值下降", "市场份额减少", 
    "市场份额增加", "延期信息披露", "引入战略投资者", "引入新股东", "引入新股东（非公开）", 
    "当地招募员工", "总部被警方调查", "扰乱市场秩序", "承担赔偿责任", "投资亏损", 
    "投资盈利", "担保规模较大", "挤兑", "授信额度上升", "授信额度减少", 
    "授信额度占用过高", "提供担保", "撤销任职资格", "收购", "新增分支机构", 
    "无法表示意见", "暂停上市", "更换基金经理", "欠薪", "欺诈", 
    "没收违法所得和非法财物", "流动性不足-应收账龄增加/过长", "澄清辟谣", "盈利能力下降", "监管入驻", 
    "监管评级下调", "盗取隐私信息", "破产清算", "禁入行业", "税务非正常户", 
    "窃取别人商业机密", "第一大股东变化", "签订对赌协议", "终身禁入行业", "经营亏损", 
    "经营期限到期", "经营激进", "经营资质瑕疵", "网站安全漏洞", "罚款", 
    "股东借款", "股东减持", "股东利益斗争", "股权冻结/强制转让", "股权查封", 
    "股权融资失败", "股权质押", "股票发行失败", "股票解禁", "股票转让-股权受让", 
    "股票转让-股权转让", "自然灾害", "获得银行信贷", "薪酬福利下降", "行业排名下降", 
    "行政处分", "被举牌", "被列为失信被执行人", "被接管", "被盗", 
    "被银行停贷", "裁员", "警告", "评级机构中止评级", "诉讼仲裁-败诉", 
    "误操作", "负债大幅增加", "财务信息造假", "财务报表更正", "责令改正", 
    "责令转让所持证券公司股权", "贷款利率高于同类", "贷款用途不一致", "贷款用途变更", "资产冻结", 
    "资产证券化融资", "资产质量下降", "资本充足不足", "资金紧张", "进入新市场", 
    "违规催收", "连续下跌", "退出市场", "造假欺诈", "重大债务到期", 
    "重大安全事故", "重大资产损失", "重大赔付", "销量上升", "销量下降", 
    "限制业务范围", "限制股东权利", "非法集资", "频繁动产融资", "骗保", 
    "高层变更", "高层失联/死亡", "高层涉嫌违法"
]

LOW_FREQ_EVENT_TYPES = [
    "关闭分支机构", "澄清辟谣", "公司涉及传销", "产品质量问题", 
    "重大安全事故", "非法集资", "第一大股东变化", "财务报表更正", 
    "授信额度上升", "产品虚假宣传", "实际控制人违规", "停产停业", 
    "引入新股东", "资金紧张", "债务融资失败", "频繁动产融资"
]

"""
This module defines groups of easily confused event types for better disambiguation
during event extraction process.
"""

CONFUSED_EVENT_TYPES = [
    # 融资/股权相关
    ["上市", "上市前融资"],
    ["股权质押", "股权冻结/强制转让"],
    ["股东减持", "股东利益斗争"],
    ["引入新股东", "引入战略投资者", "合资"],
    ["股权融资失败", "股票发行失败"],
    
    # 债务/资金问题
    ["债务违约", "债务融资失败", "债务重组", "债务展期"],
    ["资金紧张", "流动性不足-应收账龄增加/过长"],
    ["授信额度上升", "授信额度减少", "授信额度占用过高"],
    
    # 合规/监管问题
    ["财务信息造假", "造假欺诈"],
    ["内幕交易", "出具虚假证明", "财务信息造假"],
    ["公司退市", "暂停上市"],
    ["监管评级下调", "外部信用评级下调"],
    
    # 经营相关
    ["经营亏损", "投资亏损", "产品亏损"],
    ["产品质量问题", "产品召回", "产品虚假宣传"],
    ["裁员", "基层员工流失"],
    
    # 人员变动/控制权
    ["实际控制人变更", "第一大股东变化", "实际控制人失联/死亡"],
    ["高层变更", "高层涉嫌违法", "高层失联/死亡", "实际控制人失联/死亡"],
    
    # 其他容易混淆的类别
    ["收购", "被接管"],
    ["停产停业", "经营期限到期"],
    ["诉讼仲裁-败诉", "承担赔偿责任"],
    ["行政处分", "警告", "责令改正"],
    ["经营激进", "经营资质瑕疵"],
]

def get_confused_group(event_type):
    """
    Get all easily confused event types given a particular event type.
    
    Args:
        event_type (str): The event type to check
        
    Returns:
        list: List of all related event types (including the input type)
              that could be easily confused, or empty list if not in any group
    """
    for group in CONFUSED_EVENT_TYPES:
        if event_type in group:
            return group
    return []

def get_all_confused_groups():
    """
    Returns all the groups of confused event types.
    
    Returns:
        list: List of lists, each inner list is a group of confused event types
    """
    return CONFUSED_EVENT_TYPES


def get_event_type_explanation(event_type):
    """
    Get a detailed explanation for an event type to help with disambiguation
    
    Args:
        event_type (str): The event type to explain
        
    Returns:
        str: Explanation of the event type
    """
    explanations = {
        # 融资/股权相关
        "上市": "公司正式在证券交易所挂牌交易。",
        "上市前融资": "IPO之前进行的私募融资, 如天使轮、A轮等。",
        "股权质押": "公司或股东将股权作为担保物进行融资。",
        "股权冻结/强制转让": "因司法或债务问题导致的股权被冻结或强制转让。",
        "股东减持": "股东主动出售持有的公司股份。",
        "股东利益斗争": "多股东之间因控制权、利润分配等产生冲突。",
        "引入新股东": "一般是财务投资人加入，非控股性质。",
        "引入战略投资者": "有业务协同目的的投资方加入。",
        "合资": "通常是双方或多方共同出资成立新公司。",
        "股权融资失败": "私募阶段的股权融资未能达成。",
        "股票发行失败": "IPO或定增等公开市场发行失败。",
        
        # 债务/资金问题
        "债务违约": "已借的债务未能按时偿还。",
        "债务融资失败": "想借贷但未能成功获得债务融资。",
        "债务重组": "对现有债务条款进行调整，如延期、减免等。",
        "债务展期": "将到期债务的还款期限延长。",
        "资金紧张": "泛指公司现金流周转不灵。",
        "流动性不足-应收账龄增加/过长": "特指因应收账款账期过长导致的资金紧张。",
        "授信额度上升": "银行或金融机构提高对公司的授信额度。",
        "授信额度减少": "银行或金融机构降低对公司的授信额度。",
        "授信额度占用过高": "公司已使用的授信额度过高，存在风险。",
        
        # 合规/监管问题
        "内幕交易": "利用未公开信息进行股票等证券交易。",
        "出具虚假证明": "伪造或篡改报告、证件等。",
        "财务信息造假": "故意歪曲财务数据和报表信息。",
        "公司退市": "公司股票彻底从证券交易所摘牌。",
        "暂停上市": "公司股票暂时停止交易，但仍保留上市资格。",
        "监管评级下调": "来自行业主管部门的评级被下调。",
        "外部信用评级下调": "第三方信用评级机构如穆迪等下调评级。",
        
        # 经营相关
        "经营亏损": "公司主营业务出现亏损。",
        "投资亏损": "公司在理财、股权投资等非主营业务上亏损。",
        "产品亏损": "特指产品定价或成本导致的亏损。",
        "产品质量问题": "产品在功能或安全方面存在缺陷。",
        "产品召回": "公司主动或被动收回已售出的产品。",
        "产品虚假宣传": "夸大产品效果或功能，但不一定有实际质量问题。",
        "裁员": "公司主动裁撤员工。",
        "基层员工流失": "基层员工主动离职的现象。",
        
        # 人员变动/控制权
        "实际控制人变更": "掌控公司决策权的实际控制人发生更换。",
        "第一大股东变化": "持股比例最多的股东发生变化。",
        "高层变更": "公司高管的常规人事调整。",
        "高层涉嫌违法": "公司高管有涉及法律问题但尚未定罪。",
        "高层失联/死亡": "公司高管失联或死亡的高风险情况。",
        "实际控制人失联/死亡": "实际控制人失联或死亡的高风险情况。",
        
        # 其他常见易混淆类别
        "收购": "一家公司主动收购另一家公司的股权或资产。",
        "被接管": "因经营不善等原因被监管机构或其他实体接管。",
        "停产停业": "暂时或永久停止生产或业务活动。",
        "经营期限到期": "企业法定经营期限届满。",
        "诉讼仲裁-败诉": "在诉讼或仲裁中失败。",
        "承担赔偿责任": "需要对他方损失进行经济赔偿。",
        "行政处分": "受到政府部门的行政处罚。",
        "警告": "较轻微的处罚形式，通常是口头或书面警告。",
        "责令改正": "要求限期整改违规行为。",
        "经营激进": "公司采取高风险的经营策略。",
        "经营资质瑕疵": "公司经营资质不完备或有问题。",
    }
    
    return explanations.get(event_type, "未提供详细解释")


def format_examples(retrieved_docs):
    examples = "以下是参考示例，请勿处理这些示例:\n\n"
    for i, doc in enumerate(retrieved_docs):
        doc_text = doc.page_content
        doc_id = doc.metadata.get("textId", "unknown")
        
        # 提取ground truth
        ground_truth = []
        try:
            ground_truth = json.loads(doc.metadata.get("ground_truth", "[]"))
        except:
            pass
        
        # 简化的格式，减少与实际输入的相似性
        examples += f"示例{i+1}: {doc_text}\n"
        examples += f"答案: {json.dumps({'textId': doc_id, 'eventTags': ground_truth}, ensure_ascii=False)}\n\n"
    
    return examples


def format_examples_detailed(retrieved_docs):
        """
        将检索到的文档格式化为few-shot示例
        
        Args:
            retrieved_docs: 检索到的文档列表
            
        Returns:
            格式化后的示例文本
        """
        examples = ""
        for i, doc in enumerate(retrieved_docs):
            doc_text = doc.page_content
            doc_id = doc.metadata.get("textId", "unknown")
            
            # 提取ground truth
            ground_truth = []
            try:
                ground_truth = json.loads(doc.metadata.get("ground_truth", "[]"))
            except:
                pass
            
            # 格式化为示例
            examples += f"示例 {i+1}:\n"
            examples += f"'textId': {doc_id}, 'text': {doc_text}\n"
            examples += f"输出:\n"
            examples += f"```json\n"
            examples += f"{{\n"
            examples += f"  \"textId\": \"{doc_id}\",\n"
            examples += f"  \"eventTags\": {json.dumps(ground_truth, ensure_ascii=False, indent=2)}\n"
            examples += f"}}\n"
            examples += f"```\n\n"
        
        return examples

def extract_json_content(response, fallback_textId="None"):
        """
        从响应中提取JSON内容，处理各种输入类型
        
        Args:
            response: 模型响应，可能是字符串或其他类型
            fallback_textId: 当无法解析JSON时使用的默认textId
            
        Returns:
            提取的JSON对象，或者默认结构
        """
        # 1. 确保response是字符串
        if response is None:
            print("⚠️ 响应为None，返回默认结构")
            return {"textId": fallback_textId, "eventTags": []}
        
        # 检查response类型并尝试转换为字符串
        if not isinstance(response, str):
            try:
                print(f"⚠️ 响应不是字符串类型 (实际类型: {type(response)})")
                
                # 如果是字典类型，可能是LangChain新版API返回的结构
                if isinstance(response, dict) and "text" in response:
                    response = response["text"]
                # 尝试转换为字符串
                else:
                    response = str(response)
                    
                print(f"已转换响应为字符串，长度: {len(response)}")
            except Exception as e:
                print(f"⚠️ 无法将响应转换为字符串: {e}")
                return {"textId": fallback_textId, "eventTags": []}
        
        # 2. 尝试从```json块中提取JSON
        try:
            match = re.search(r"```json\s*(\{.*?\})\s*```", response, re.DOTALL)
            if match:
                json_str = match.group(1)
                return json.loads(json_str)
        except Exception as e:
            print(f"⚠️ 无法从JSON代码块提取: {e}")
        
        # 3. 尝试直接解析整个响应为JSON
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass
        
        # 4. 尝试从响应中找到最外层的{}内容
        try:
            match = re.search(r"(\{.*\})", response, re.DOTALL)
            if match:
                json_str = match.group(1)
                return json.loads(json_str)
        except Exception:
            pass
        
        # 5. 最后尝试找到任何可能的JSON内容
        try:
            # 查找所有可能的JSON对象并尝试解析最大的一个
            all_matches = re.findall(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", response, re.DOTALL)
            if all_matches:
                # 选择最长的匹配，很可能是完整的JSON
                json_str = max(all_matches, key=len)
                return json.loads(json_str)
        except Exception:
            pass
        
        # 所有尝试都失败，返回默认结构
        print("⚠️ 无法从响应中提取有效JSON，返回默认结构")
        return {
            "textId": fallback_textId,
            "eventTags": []
        }

def extract_qwen_json(response, fallback_textId="None"):
    # First, try to find JSON that appears after common markers
    markers = [
        "### ",
        "现在开始处理文本",
        "输出：",
        "答案：",
        "结果：",
        "JSON结果：",
        "最终输出：",
        "\n\n{",  # JSON starting on new line
    ]
    
    # Look for JSON after these markers (search from the end backwards)
    for marker in markers:
        marker_pos = response.rfind(marker)  # Find last occurrence
        if marker_pos != -1:
            search_start = marker_pos + len(marker)
            # Find JSON starting from this position
            for start in range(search_start, len(response)):
                if start < len(response) and response[start] == '{':
                    brace_count = 0
                    for i in range(start, len(response)):
                        if response[i] == '{':
                            brace_count += 1
                        elif response[i] == '}':
                            brace_count -= 1
                            if brace_count == 0:
                                try:
                                    json_str = response[start:i+1]
                                    parsed = json.loads(json_str)
                                    # Validate it has the expected structure
                                    if isinstance(parsed, dict) and 'textId' in parsed:
                                        return parsed
                                except:
                                    break
    
    # Fallback: search from the end of the response backwards
    # This finds the LAST valid JSON in the response
    for start in range(len(response) - 1, -1, -1):
        if response[start] == '}':
            # Found a closing brace, now find the matching opening brace
            brace_count = 0
            for i in range(start, -1, -1):
                if response[i] == '}':
                    brace_count += 1
                elif response[i] == '{':
                    brace_count -= 1
                    if brace_count == 0:
                        try:
                            json_str = response[i:start+1]
                            parsed = json.loads(json_str)
                            # Validate it has the expected structure
                            if isinstance(parsed, dict) and 'textId' in parsed:
                                return parsed
                        except:
                            break
    
    # If nothing found, return fallback
    return {"textId": fallback_textId, "eventTags": []}
    