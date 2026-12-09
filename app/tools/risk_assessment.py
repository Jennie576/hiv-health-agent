from typing import Dict


def assess_hiv_risk(
    exposure_type: str,
    condom_used: bool | None = None,
    partner_status: str = "unknown",
    hours_since_exposure: int | None = None
) -> Dict:
    """
    HIV 暴露风险教育型评估工具。

    注意：
    - 不做医学诊断
    - 不输出具体感染概率
    - 仅用于风险分层和就医引导
    """

    result = {
        "risk_level": "unknown",
        "pep_recommended": False,
        "reason": "",
        "action": ""
    }

    # 低风险/日常接触
    low_risk_exposures = {
        "handshake",
        "hug",
        "shared_meal",
        "mosquito_bite"
    }

    if exposure_type in low_risk_exposures:
        result["risk_level"] = "low"
        result["reason"] = "该情况通常不属于 HIV 的主要传播途径。"
        result["action"] = "一般不需要因该行为进行 HIV 暴露后处置。"
        return result

    # 性接触
    if exposure_type in {
    "sexual_exposure",
    "vaginal_sex",
    "anal_sex"
    }:
        if condom_used is True:
            result["risk_level"] = "lower"
            result["reason"] = "使用安全套通常能够降低 HIV 传播风险。"
        else:
            result["risk_level"] = "needs_assessment"
            result["reason"] = "未采取保护措施的性接触需要结合具体暴露情况进一步评估。"

        if hours_since_exposure is not None and hours_since_exposure <= 72:
            result["pep_recommended"] = True
            result["action"] = "建议尽快前往专业医疗机构评估是否适合进行 PEP。"
        else:
            result["action"] = "建议前往专业医疗机构进行风险评估并咨询检测安排。"

        return result

    # 共用针具 / 血液暴露
    if exposure_type in {
        "shared_needle",
        "blood_exposure"
    }:
        result["risk_level"] = "needs_assessment"
        result["reason"] = "该情况涉及潜在血液暴露，需要专业评估。"

        if hours_since_exposure is not None and hours_since_exposure <= 72:
            result["pep_recommended"] = True
            result["action"] = "建议尽快前往医疗机构评估 PEP。"
        else:
            result["action"] = "建议尽快进行专业咨询并安排后续检测。"

        return result

    # 无法识别
    result["risk_level"] = "unknown"
    result["reason"] = "当前信息不足，无法完成风险分层。"
    result["action"] = "建议补充暴露方式、是否采取保护措施以及距离暴露的时间。"

    return result