from typing import Dict

def format_shap_force_payload(base_value: float, shap_values: dict) -> dict:
    return {
        'base_value': base_value,
        'shap_values': shap_values
    }
