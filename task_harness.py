"""Ground real model advice in an explicitly requested, executable camera rule.

The creation form already specifies the action and camera. A small model's
unrelated chat-tool suggestion cannot veto a fully validated literal request.
Model execution and its original suggestion remain visible in the receipt.
"""
import re
from detection_rules import compile_rule,validate_rule,RULE_SCHEMA
from task_plan import CREATE_TOOL,NO_ACTION


def plan_request(text,infer,*,strict_model=False):
    try:
        if re.search(r'搜索|检索|查询|查找|找一下|找出|回看',text):
            raise ValueError('历史画面查找请使用文/图搜；检测任务用于后续画面出现条件时提醒。')
        if re.search(r'(?:不要|不用|别|不想)(?:再)?(?:给我|帮我)?(?:创建|设置|开启|部署|提醒)|(?:不是|并非)(?:要|想)?(?:创建|设置|开启|部署|提醒|监测|检测)|(?:取消|停止|暂停|删除)(?:当前|这个|所有|该)?(?:任务|监测|检测|提醒)',text):
            raise ValueError('这条指令要求取消或停止，请在任务列表暂停或删除对应任务。')
        if re.search(r'(?:不穿|没有穿|未穿|不是|并非)(?:着|一件)?(?:黑|白|灰|红|蓝|绿|黄|橙|棕|粉|紫)(?:色)?',text):
            raise ValueError('当前请写出要检测的具体衣服颜色；暂不支持排除某种颜色的检测条件。')
        plan=compile_rule(text)
        if plan is None:
            raise ValueError('当前支持人物出现或停留、疑似快递到访、车辆进入或占位、宠物进入、物品留置或取走；暂不支持定时、人数统计、身份及复杂动作。')
        plan=validate_rule(plan)
    except ValueError as exc:
        return dict(original=text,executed=False,cache_hit=False,mode='rule_validation',model=None,
                    parser='application_rule_guard',proposed_tool=NO_ACTION,tool_schema=RULE_SCHEMA,
                    plan=None,restriction=str(exc),outputs=[],stages=[],model_calls=0)
    result=dict(infer(text))
    if strict_model or result.get('executed')is not True or result.get('mode')!='ea6530_npu':
        return result
    proposed=result.get('proposed_tool')
    result['model_proposed_tool']=proposed
    if proposed==CREATE_TOOL and result.get('plan')==plan:
        result['routing_source']='model_with_rule_validation'
        return result
    if result.get('error'):result['model_advice_error']=result.pop('error')
    result.pop('restriction',None)
    result.update(proposed_tool=CREATE_TOOL,tool_schema=RULE_SCHEMA,plan=plan,
                  routing_source='validated_user_request',parser='validated_rule_fallback',
                  condition_source='application_rule_compiler',
                  decision_basis='explicit_user_creation_and_validated_literal_rule')
    return result
