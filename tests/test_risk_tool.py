from app.tools.risk_assessment import assess_hiv_risk


cases = [
    {
        "name": "共同进餐",
        "params": {
            "exposure_type": "shared_meal"
        }
    },
    {
        "name": "无保护性行为 24 小时",
        "params": {
            "exposure_type": "vaginal_sex",
            "condom_used": False,
            "partner_status": "unknown",
            "hours_since_exposure": 24
        }
    },
    {
        "name": "共用针具 100 小时",
        "params": {
            "exposure_type": "shared_needle",
            "hours_since_exposure": 100
        }
    }
]


for case in cases:
    print("\n" + "=" * 50)
    print("测试场景：", case["name"])

    result = assess_hiv_risk(
        **case["params"]
    )

    print(result)