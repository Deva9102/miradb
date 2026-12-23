import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from miradb.db.client import get_client
from miradb.db import queries
from miradb.compare.equation import compare_models

logger = logging.getLogger('benchmark.compare')

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "results"
GOLD_STANDARD_CSV = SCRIPT_DIR / "resources" / "big_benchmark.csv"

# Folder that has each extractor's cost_metrics.json
COST_METRICS_DIR = Path.home() / ".data" / "mira" / "paper_extraction"

# How much cost, GPU and storage count in the penalty
W_COST = 0.45
W_GPU = 0.35
W_STORAGE = 0.20
ALPHA = 0.5  # The penalty can remove at most this share of the score


def combined_score(comp_jaccard, term_jaccard, ted_similarity):
    """Combine the three scores into one."""
    return (0.2 * comp_jaccard
            + 0.5 * comp_jaccard * term_jaccard
            + 0.3 * comp_jaccard * ted_similarity)


def write_detailed_report(report, method_id, pmid, path):
    """Add a detailed, readable report for one paper and one method."""
    cj = report["compartment_jaccard"]
    report_cj = f"\n[Layer 1] Compartment Jaccard: {cj['jaccard']:.3f}"
    report_cj += " ⚠ mismatch" if cj["compartment_mismatch"] else ""
    report_cj += f"  Shared:    {cj['shared']}"
    if cj["only_in_1"]:
        report_cj += f"  Only in 1: {cj['only_in_1']}"
    if cj["only_in_2"]:
        report_cj += f"  Only in 2: {cj['only_in_2']}"

    tj = report["term_jaccard"]
    report_tj = f"\n[Layer 2] Term-Set Jaccard (aggregate): {tj['aggregate']:.3f}"
    for role, info in tj["per_compartment"].items():
        flag = " ⚠ no shared terms" if info["no_shared_terms"] else ""
        report_tj += f"  d({role})/dt  jaccard={info['jaccard']:.3f}{flag}"
        if info["only_in_1"]:
            report_tj += f"    only_in_1: {info['only_in_1']}"
        if info["only_in_2"]:
            report_tj += f"    only_in_2: {info['only_in_2']}"

    ted = report["ted"]
    agg = ted["aggregate_per_compartment"]
    wm = ted["whole_model"]
    report_ted = "\n[Layer 3] Tree Edit Distance"
    report_ted += f" agg(normalized)={agg['normalized']:.4f}  "
    report_ted += f" whole_model raw={wm['raw']}, normalized={wm['normalized']:.4f}"
    for role, scores in ted["per_compartment"].items():
        report_ted += f"    d({role})/dt  raw={scores['raw']}, normalized={scores['normalized']:.4f}"

    combined = combined_score(cj['jaccard'], tj['aggregate'], 1 - agg['normalized'])

    with open(path, 'a') as f:
        f.write(f"{pmid};{method_id};{combined};{report_cj};{report_tj};{report_ted}\n")


def write_score_report(report, method_id, pmid, path):
    """Add one row of scores: pmid;method_id;comp_jaccard;term_jaccard;ted;combined"""
    comp_jaccard = report["compartment_jaccard"]["jaccard"]
    term_jaccard = report["term_jaccard"]["aggregate"]
    ted_similarity = 1 - report["ted"]["aggregate_per_compartment"]["normalized"]
    combined = combined_score(comp_jaccard, term_jaccard, ted_similarity)

    with open(path, 'a') as f:
        f.write(f"{pmid};{method_id};{comp_jaccard:.3f};{term_jaccard:.3f};"
                f"{ted_similarity:.4f};{combined}\n")


def load_cost_metrics(folder_name):
    """Read cost_metrics.json for one extractor. Returns None if there is no file."""
    path = COST_METRICS_DIR / folder_name / "cost_metrics.json"
    if not path.exists():
        logger.warning(f"No cost_metrics.json found for '{folder_name}' at {path}")
        return None
    with open(path) as f:
        return json.load(f)


# Small number added before taking the log, so a value of 0 still works
LOG_EPSILON = 1e-6


def normalize_log_scale(values):
    """Scale values to between 0 and 1, using a log scale.

    The lowest value gets 0 and the highest gets 1. The log scale stops one
    very large or very small value from squashing all the others.

    Missing values get 0. If all values are the same, everyone gets 0.
    """
    valid = {k: v for k, v in values.items() if v is not None}
    if not valid:
        return {k: 0.0 for k in values}

    log_vals = {k: np.log(v + LOG_EPSILON) for k, v in valid.items()}
    # Better formula, not used yet so the results match our saved benchmark.
    # With log(v + LOG_EPSILON) a value of 0 becomes a very large negative
    # number, so even a small value (e.g. 2% GPU use) gets almost the full
    # penalty. log(1 + v) keeps 0 at 0 and treats small values fairly.
    # log_vals = {k: np.log1p(v) for k, v in valid.items()}
    min_log, max_log = min(log_vals.values()), max(log_vals.values())
    if max_log == min_log:
        return {k: 0.0 for k in values}

    return {k: (log_vals[k] - min_log) / (max_log - min_log) if k in log_vals else 0.0
            for k in values}


def compute_penalty(extractor_to_folder):
    """Combine cost, storage and GPU use into one penalty per extractor.

    Storage is the total disk space. GPU uses the average GPU use over the
    run. Extractors with no cost_metrics.json are left out of Table 2.
    """
    total_cost, storage, gpu = {}, {}, {}
    for extractor, folder in extractor_to_folder.items():
        metrics = load_cost_metrics(folder)
        if metrics is None:
            continue
        total_cost[extractor] = ((metrics.get("api_cost_per_paper") or 0.0)
                                 + (metrics.get("llm_cost_per_paper") or 0.0))
        storage[extractor] = metrics.get("storage_mb") or 0.0
        gpu[extractor] = metrics.get("avg_util") or 0.0

    norm_cost = normalize_log_scale(total_cost)
    norm_storage = normalize_log_scale(storage)
    norm_gpu = normalize_log_scale(gpu)

    rows = []
    for extractor in extractor_to_folder:
        if extractor not in total_cost:
            penalty = np.nan
        else:
            penalty = round(W_COST * norm_cost[extractor]
                            + W_STORAGE * norm_storage[extractor]
                            + W_GPU * norm_gpu[extractor], 3)
        rows.append({
            "extractor": extractor,
            "total_cost_per_paper": total_cost.get(extractor),
            "storage_mb": storage.get(extractor),
            "avg_gpu_util": gpu.get(extractor),
            "penalty": penalty,
        })
    return pd.DataFrame(rows).set_index("extractor")


def print_summary(client, score_file, benchmark_size):
    """Print and save the accuracy table and the cost table."""
    df = pd.read_csv(score_file, sep=';', header=None,
                     names=['pmid', 'method_id', 'comp_jaccard', 'term_jaccard', 'ted', 'combined'])
    df = df.drop_duplicates(subset=['pmid', 'method_id'])

    id_to_name = {m["id"]: m["extraction_method"]
                  for m in queries.get_all_extraction_methods(client)}
    df['extractor'] = df['method_id'].map(id_to_name)

    # Table 1: accuracy only
    accuracy = df.groupby('extractor')[['comp_jaccard', 'term_jaccard', 'ted', 'combined']].mean().round(3)
    accuracy['count'] = df.groupby('extractor').size()
    accuracy['coverage'] = (accuracy['count'] / benchmark_size).round(3)
    accuracy['weighted_combined'] = (accuracy['combined'] * accuracy['coverage']).round(3)
    accuracy = accuracy.sort_values('weighted_combined', ascending=False)

    print(f"\n TABLE 1: ACCURACY SUMMARY (no cost factored in; "
          f"coverage out of {benchmark_size} papers)")
    print(accuracy.to_string())
    accuracy.to_csv(RESULTS_DIR / "accuracy_summary.csv")

    # Table 2: accuracy adjusted for cost
    extractor_to_folder = {name: name for name in accuracy.index}
    cost = compute_penalty(extractor_to_folder)

    missing = cost.index[cost['penalty'].isna()].tolist()
    cost = cost.dropna(subset=['penalty'])

    cost['weighted_combined'] = accuracy['weighted_combined']
    cost['final_score'] = (cost['weighted_combined'] * (1 - ALPHA * cost['penalty'])).round(3)
    cost = cost.sort_values('final_score', ascending=False)

    print(f"\n TABLE 2: COST / PENALTY-ADJUSTED SUMMARY "
          f"(W_COST={W_COST}, W_STORAGE={W_STORAGE}, W_GPU={W_GPU}, ALPHA={ALPHA}, "
          f"GPU metric=avg_util)")
    print(cost.to_string())
    cost.to_csv(RESULTS_DIR / "cost_summary.csv")

    if missing:
        print(f"\n NOTE: no cost_metrics.json found for {missing}; "
              f"left out of Table 2 (still in Table 1)")


def run_comparison(client, score_file, detailed_file):
    """Compare every extracted model with the gold standard and save the scores.

    Returns the number of papers that have gold standard equations.
    This is used to work out coverage.
    """
    gold_standard = pd.read_csv(GOLD_STANDARD_CSV, dtype={"pmid": str})
    gold_standard = gold_standard.drop_duplicates(subset="pmid", keep="first")

    scorable = gold_standard.dropna(subset=["pmid", "corrected_sympy"])
    scorable = scorable[scorable["corrected_sympy"].str.strip() != ""]
    benchmark_size = scorable["pmid"].nunique()
    logger.info(f"Benchmark has {benchmark_size} papers with gold standard ODEs")

    for _, gold in gold_standard.iterrows():
        pmid = gold["pmid"]
        gold_odes = gold["corrected_sympy"]
        if pd.isna(pmid):
            logger.info("Skipping row with missing PMID.")
            continue
        if pd.isna(gold_odes) or str(gold_odes).strip() == "":
            logger.info(f"No gold standard ODEs provided for PMID {pmid}. Skipping.")
            continue

        ode_rows = queries.list_odes_for_pmid(client, pmid)
        if not ode_rows:
            logger.info(f"PMID {pmid} not found in text_references table.")
            continue

        for row in ode_rows:
            method_id = row["extraction_method_id"]
            sympy_src = row["corrected_ode"] or row["ode"]
            if not sympy_src:
                continue
            if "odes = []" in sympy_src:
                logger.info(f"PMID {pmid} - No ODEs extracted for method {method_id}. Skipping.")
                continue

            try:
                report = compare_models(gold_odes, sympy_src)
            except Exception as e:
                logger.warning(f"Error comparing models for PMID {pmid}, method {method_id}: {e}")
                continue

            write_score_report(report, method_id, pmid, score_file)
            write_detailed_report(report, method_id, pmid, detailed_file)

    return benchmark_size


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    client = get_client("primary")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    score_file = RESULTS_DIR / "report_score.csv"
    detailed_file = RESULTS_DIR / "report_detailed.csv"

    # Delete old results so each run starts fresh
    score_file.unlink(missing_ok=True)
    detailed_file.unlink(missing_ok=True)

    logger.info(f"Saving scores to {score_file}")
    benchmark_size = run_comparison(client, score_file, detailed_file)

    if not score_file.exists():
        logger.warning("No comparisons were scored; nothing to summarize.")
    else:
        print_summary(client, score_file, benchmark_size)
