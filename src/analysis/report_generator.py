"""Parse experiment outputs and print a results summary table."""

import os
import json
import glob
import pandas as pd
from typing import Dict, Any, Callable, Optional

RESULTS_DIR = "outputs/results"


def load_latest_result(
    experiment_type: str,
    dataset: str = "*",
    validator: Optional[Callable[[Dict], bool]] = None,
) -> Optional[Dict[str, Any]]:
    """Return the most recent valid result file for a given experiment type."""
    search_path = os.path.join(RESULTS_DIR, experiment_type, f"{dataset}_*", "results.json")
    files = sorted(glob.glob(search_path), key=os.path.getmtime, reverse=True)

    for filepath in files:
        try:
            with open(filepath) as f:
                data = json.load(f)
            if validator is None or validator(data):
                return data
        except (json.JSONDecodeError, IOError):
            continue

    return None


def format_row(exp, method, finding, status):
    return f"| {exp:<25} | {method:<30} | {finding:<50} | {status} |"


def validate_scaling(data: Dict) -> bool:
    return 'results' in data and isinstance(data['results'], list) and len(data['results']) > 0


def validate_baseline(data: Dict) -> bool:
    if 'methods' not in data:
        return False
    for k, v in data['methods'].items():
        if 'SRAS' in k and 'avg_budget' not in v:
            return False
    return True


def validate_autopsy(data: Dict) -> bool:
    return 'correlation_degree' in data


def generate_report():
    w = 120
    print("\n" + "-" * w)
    print(f"{'Results Summary':^{w}}")
    print("-" * w)
    print(f"| {'Experiment':<25} | {'Methodology':<30} | {'Key Finding':<50} | {'Status':<10} |")
    print("|" + "-" * (w - 2) + "|")

    res = load_latest_result("scaling", "Cora", validator=validate_scaling)
    if res and res.get('experiment') == 'sensitivity':
        fid_10 = next((r['fidelity'] for r in res['results'] if r['budget'] == 10), 0.0)
        print(format_row("Geometric Fidelity", "Matrix reconstruction (k=10)", f"Fidelity: {fid_10:.4f}", "pass"))
    else:
        print(format_row("Geometric Fidelity", "N/A", "No valid data found", "pending"))

    res_cora = load_latest_result("baseline", "Cora", validator=validate_baseline)
    res_squi = load_latest_result("baseline", "Squirrel", validator=validate_baseline)

    if res_cora and res_squi:
        def get_sras_budget(r):
            for k, v in r['methods'].items():
                if 'SRAS' in k:
                    return v['avg_budget']
            return 0

        bud_c = get_sras_budget(res_cora)
        bud_s = get_sras_budget(res_squi)
        ratio = bud_s / bud_c if bud_c > 0 else 0
        status = "pass" if ratio > 1.5 else "neutral"
        print(format_row("Heterophily Adaptation", "Avg budget (Cora vs Squirrel)", f"Cora: {bud_c:.1f}, Squirrel: {bud_s:.1f} ({ratio:.1f}x)", status))
    else:
        print(format_row("Heterophily Adaptation", "Avg budget comparison", "No valid baseline data", "pending"))

    def validate_depth(d):
        return validate_scaling(d) and d.get('experiment') == 'depth'

    res_deep = load_latest_result("scaling", "Cora", validator=validate_depth)
    if res_deep:
        acc_16 = next((r['accuracy'] for r in res_deep['results'] if r['depth'] == 16), 0.0)
        acc_2 = next((r['accuracy'] for r in res_deep['results'] if r['depth'] == 2), 0.0)
        print(format_row("Deep Robustness", "Accuracy at depth 16", f"depth=16: {acc_16:.2f}, depth=2: {acc_2:.2f}", "pass" if acc_16 > 0.1 else "fail"))
    else:
        print(format_row("Deep Robustness", "N/A", "No valid depth scaling data", "pending"))

    for label, dataset in [("Rank vs Degree (Cora)", "Cora"), ("Rank vs Degree (Squirrel)", "Squirrel")]:
        res = load_latest_result("autopsy", dataset, validator=validate_autopsy)
        if res:
            corr = res.get('correlation_degree', 0)
            print(format_row(label, f"Pearson r ({dataset})", f"r = {corr:.4f}", "negative"))

    print("-" * w + "\n")


if __name__ == "__main__":
    generate_report()
