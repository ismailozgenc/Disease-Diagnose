import json
import re
import numpy as np
import pandas as pd
from pathlib import Path

REGISTRY_PATH = Path(__file__).resolve().parent

with open(REGISTRY_PATH / "features_registry.json", "r", encoding="utf-8") as f:
    FEATURES = json.load(f)

with open(REGISTRY_PATH / "diseases.json", "r", encoding="utf-8") as f:
    DISEASES = json.load(f)


def _normalize_key(s: str):
    if s is None:
        return None
    return re.sub(r"\s+","_", str(s).strip().lower())


def get_ui_schema(disease: str):
    ds = DISEASES.get(disease)
    if not ds:
        raise KeyError(f"Unknown disease: {disease}")

    ui_schema = []
    for feat_key in ds["features"]:
        feat = FEATURES.get(feat_key)
        if not feat:
            raise KeyError(f"Feature {feat_key} not defined in registry.")
        # apply per-disease overrides:
        overrides = ds.get("overrides", {}).get(feat_key, {})
        item = {
            "name": feat["canonical_name"],
            "key": feat_key,
            "label": overrides.get("display_name", feat.get("display_name")),
            "widget": overrides.get("ui_widget", feat.get("ui_widget")),
            "choices": overrides.get("choices", feat.get("choices")),
            "icon": overrides.get("icon", feat.get("icon")),
            "required": overrides.get("required", feat.get("required", False)),
            "tooltip": overrides.get("tooltip", feat.get("tooltip", "")),
            "min": overrides.get("min", feat.get("min")),
            "max": overrides.get("max", feat.get("max"))
        }
        ui_schema.append(item)
    return ui_schema


def _parse_numeric(v):
    if v is None or (isinstance(v, str) and v.strip()==""):
        return np.nan
    if isinstance(v, (int, float, np.number)):
        return float(v)
    s = str(v).strip().replace(",", ".")
    # remove non numeric except minus and dot
    s = re.sub(r"[^0-9\.\-]", "", s)
    try:
        return float(s) if s!="" else np.nan
    except:
        return np.nan


def _map_using_accepts(val, accepts: dict):
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in accepts:
        return accepts[s]
    # accept exact match ignoring case
    for k,v in accepts.items():
        if str(k).strip().lower() == s:
            return v
    return None


def standardize_raw_input(user_raw: dict, disease: str):
    ds = DISEASES.get(disease)
    if ds is None:
        raise KeyError(disease)

    out = {}
    for feat_key in ds["features"]:
        feat = FEATURES[feat_key]
        canonical_name = feat["canonical_name"]
        raw_val = user_raw.get(canonical_name)  
        accepts = feat.get("accepted_inputs", {})
        mapped = _map_using_accepts(raw_val, accepts)
        if mapped is not None:
            out[canonical_name] = mapped
            continue

        t = feat.get("type")
        if t == "numeric":
            out[canonical_name] = _parse_numeric(raw_val)
        elif t == "binary":
            accepts = feat.get("accepted_inputs", {})
            mapped = _map_using_accepts(raw_val, accepts)
            if mapped is not None:
                out[canonical_name] = int(mapped)
            else:
                s = str(raw_val).strip().lower() if raw_val is not None else ""
                if s in ("yes","y","true","1"):
                    out[canonical_name] = 1
                elif s in ("no","n","false","0",""):
                    out[canonical_name] = 0
                else:
                    out[canonical_name] = np.nan
        else:  # categorical / free text
            out[canonical_name] = raw_val if raw_val is not None and raw_val != "" else np.nan

    return out


def normalize_input(std_dict: dict, disease: str, model_preprocessor=None):
    ds = DISEASES[disease]
    df = pd.DataFrame([std_dict])
    for feat_key in ds["features"]:
        feat = FEATURES[feat_key]
        col = feat["canonical_name"]
        if col not in df.columns:
            continue
        val = df.at[0, col]
        if not (isinstance(val, float) and np.isnan(val)) and feat.get("value_map"):
            vm = feat["value_map"]
            if val in vm.values():
                df.at[0, col] = val
            else:
                if str(val) in vm:
                    df.at[0, col] = vm[str(val)]
                else:
                    found = None
                    sval = str(val).strip().lower()
                    for k, v in vm.items():
                        if str(k).strip().lower() == sval:
                            found = v
                            break
                    if found is not None:
                        df.at[0, col] = found
                    else:
                        df.at[0, col] = val

    if model_preprocessor is not None:
        expected = None
        if hasattr(model_preprocessor, "feature_names_in_"):
            expected = list(model_preprocessor.feature_names_in_)
        else:
            expected = ds.get("model_input_order", None)
        if expected:
            for c in expected:
                if c not in df.columns:
                    df[c] = np.nan
            df = df[expected]
    return df
