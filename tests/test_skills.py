from app.skills import skill_registry


print("已注册 Skills：")

skills = skill_registry.list_skills()

for name, description in skills.items():
    print(
        f"- {name}: {description}"
    )