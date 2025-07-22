import json

with open("./utils/schema.json", "r") as f:
    SCHEMA = json.load(f)

def normalize_input(user_input: dict, disease: str):
    schema = SCHEMA[disease]
    aliases = schema["feature_aliases"]
    mappings = schema.get("categorical_mappings", {})
    numeric_fields = schema["numeric_fields"]

    normalized = {}
    for canonical_name, alias_list in aliases.items():
        for alias in alias_list:
            if alias in user_input:
                value = user_input[alias]
                if canonical_name in mappings:
                    value_lower = str(value).strip().lower()
                    value = mappings[canonical_name].get(value_lower, value)
                normalized[canonical_name] = value
                break  # stop after finding first match

    for field in numeric_fields:
        if field in user_input and field not in normalized:
            normalized[field] = user_input[field]

    final = {}
    for k, v in normalized.items():
        try:
            final[k] = float(v) if '.' in str(v) else int(v)
        except:
            final[k] = v 

    return final
