"""Extract models from papers and measure how much each extractor costs.

By default this reads the PMIDs in positive_papers.tsv (the papers marked as
relevant). You can use a different list with --pmids-file or by setting
MIRADB_POSITIVE_PAPERS.

After the run, it saves GPU use, disk space and LLM/API cost per paper to
cost_metrics.json.

Examples:
    python scripts/generate_template_models.py --extractor mineru --method image
    python scripts/generate_template_models.py --extractor xml
    python scripts/generate_template_models.py --extractor xml \\
        --pmids-file benchmark/resources/big_benchmark.csv
"""
import argparse
import gc
import json
import logging
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd
import pystow
import tqdm

from mira.openai_utility import OpenAIClient
from mira.sources.sympy_ode.paper_extraction import (
    get_template_model_from_pmid, get_pmid_pmc_download_mapping,)
from mira.modeling import Model
from mira.modeling.ode import OdeModel

REPO_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = REPO_ROOT / "logs"

# File with the list of papers to process.
# Can be changed with MIRADB_POSITIVE_PAPERS or --pmids-file.
POSITIVE_PAPERS_PATH = Path(
    os.environ.get("MIRADB_POSITIVE_PAPERS",
                   Path.home() / "mira_data" / "positive_papers.tsv")
)

BASE = pystow.module("mira", "paper_extraction")
logger = logging.getLogger(__name__)

LLM_MODEL = "gpt-5.4-mini"
# Price in USD per million tokens. Update these if the model or price changes.
LLM_INPUT_RATE = 0.75
LLM_OUTPUT_RATE = 4.50

# Folder name where each extractor's models are saved.
# These must match the names in miradb/db/extraction_methods.json.
# Extractors not listed here get "{extractor}_{method}", e.g. mineru_image.
TM_FOLDER_NAMES = {
    "marker": "marker",
    "xml": "xml_extraction",
    "chandra": "chandra",
    "docling": "docling",
    "pix2text": "pix2text",
    "llamaparse": "llamaparse_text",
    "reducto": "reducto_text",
    "glmocr": "glm_ocr",
    "glmocr_hf": "glmocr_hf",
    "nougat": "nougat_text",
}

# Folder inside each paper's directory where an extractor saves its raw output.
# Used to measure disk space. MinerU is found separately, and xml has no
# raw output folder.
RAW_FOLDER_NAMES = {
    "marker": "marker",
    "pix2text": "pix2text",
    "docling": "docling",
    "chandra": "chandra",
    "paddleocr": "paddleocr",
    "llamaparse": "llamaparse",
    "reducto": "reducto",
    "glmocr": "glmocr",
    "glmocr_hf": "glmocr_selfhosted",
    "nougat": "nougat",
}

# All extractors that --extractor accepts.
EXTRACTORS = ["mineru", "marker", "xml", "chandra", "docling", "pix2text",
              "paddleocr", "llamaparse", "reducto", "glmocr", "glmocr_hf", "nougat"]


def setup_logging(run_stamp):
    """Log to a file in logs/ and to the screen."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"app_{run_stamp}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        force=True,
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )
    logger.info(f"Log file path: {log_file}")
    return log_file


def load_pmids(path):
    """Read the PMIDs from a CSV or TSV file that has a 'pmid' or 'PMID' column."""
    path = Path(path).expanduser()
    sep = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    df = pd.read_csv(path, sep=sep, dtype=str)
    col = next((c for c in df.columns if c.strip().lower() == "pmid"), None)
    if col is None:
        raise ValueError(f"No 'pmid' column in {path}; found {list(df.columns)}")
    return df[col].dropna().str.strip().drop_duplicates().tolist()


def read_progress(progress_file):
    """Return the PMIDs already tried and the PMIDs that worked."""
    if not progress_file.exists():
        return set(), set()
    df = pd.read_csv(progress_file, header=None, names=["pmid", "status", "error"],
                     sep=";", quotechar='"', on_bad_lines="skip", dtype=str)
    attempted = set(df["pmid"].dropna())
    succeeded = set(df.loc[df["status"] == "success", "pmid"].dropna())
    return attempted, succeeded


def record_progress(progress_file, pmid, status, error=""):
    """Add one line to the progress file: pmid;status;error."""
    # Remove ; and line breaks from the error so the line stays readable.
    error = str(error).replace(";", ",").replace("\n", " ")
    with open(progress_file, "a") as f:
        f.write(f"{pmid};{status};{error}\n")


def _concept_to_json(concept):
    """Turn a concept into a plain dict so it can be saved as JSON."""
    if isinstance(concept, dict):
        return concept
    if hasattr(concept, "to_json"):
        return concept.to_json()
    raise TypeError(f"Unexpected concept type: {type(concept)}")


def result_to_intermediates(result):
    """Collect the in-between results (equations, concepts, cost) into a dict."""
    concepts = None
    grounding = result.grounding
    if grounding is not None and grounding.concepts:
        try:
            concepts = {k: _concept_to_json(v) for k, v in grounding.concepts.items()}
        except Exception as e:
            logger.warning(f"Error processing grounding concepts: {e}")
            logger.debug("Grounding error details", exc_info=True)

    return {
        "ode_str": result.extraction.ode_str if result.extraction else None,
        "corrected_ode_str": result.correction.ode_str if result.correction else None,
        "concepts": concepts,
        "extraction_file": result.extraction_file,
        "api_cost": getattr(result, "api_cost", 0.0),
    }


def save_with_intermediates(template_model, result, pmid, folder_name,
                            annotation_result=None, scenarios=None):
    """Save the model, the in-between results, and the scenarios and
    annotations if there are any.

    An empty scenarios list is still saved, so we can tell "no parameter
    tables in the paper" apart from "paper not processed".
    """
    out_dir = BASE.join(pmid) / "tm" / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)

    intermediates = {"ode": result_to_intermediates(result)}
    if annotation_result is not None and annotation_result.status != "failed":
        intermediates["annotations"] = {
            "provenance": annotation_result.provenance,
            "medline_indexed": annotation_result.medline_indexed,
        }
    with open(out_dir / f"{pmid}_intermediates.json", "w") as f:
        json.dump(intermediates, f, indent=2)
    with open(out_dir / f"{pmid}.json", "w") as f:
        json.dump(template_model.to_json(), f, indent=2)
    if scenarios is not None:
        # Some values are formulas like 1/5.2, so save them as text.
        with open(out_dir / f"{pmid}_scenarios.json", "w") as f:
            json.dump([s.to_json() for s in scenarios], f, indent=2, default=str)


def unpack_pipeline_output(output):
    """Split what get_template_model_from_pmid returns into 4 parts.

    Different mira versions return 2, 3 or 4 values:
        (tm, result)
        (tm, result, scenarios)
        (tm, result, annotation_result, scenarios)
    Anything missing comes back as None.
    """
    if len(output) == 4:
        return output
    if len(output) == 3:
        tm, result, scenarios = output
        return tm, result, None, scenarios
    if len(output) == 2:
        tm, result = output
        return tm, result, None, None
    raise ValueError(f"Unexpected pipeline output with {len(output)} items")


def _dir_size_bytes(path):
    """Total size of all files in a folder."""
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _find_raw_dir(extractor, paper_base):
    """Find the folder with an extractor's raw output for one paper."""
    if extractor == "mineru":
        # MinerU saves into a folder named after the PDF, with vlm/ or auto/ inside.
        if not paper_base.exists():
            return None
        for child in paper_base.iterdir():
            if child.is_dir() and ((child / "vlm").exists() or (child / "auto").exists()):
                return child
        return None
    raw_name = RAW_FOLDER_NAMES.get(extractor)
    if raw_name is None:
        return None
    raw_dir = paper_base / raw_name
    return raw_dir if raw_dir.exists() else None


def compute_storage_footprint_mb(pmids, extractor, tm_folder_name):
    """Disk space (MB) used by the saved models and raw output for these papers."""
    total_bytes = 0
    for pmid in pmids:
        paper_base = BASE.join(pmid)
        tm_dir = paper_base / "tm" / tm_folder_name
        if tm_dir.exists():
            total_bytes += _dir_size_bytes(tm_dir)
        raw_dir = _find_raw_dir(extractor, paper_base)
        if raw_dir is not None:
            total_bytes += _dir_size_bytes(raw_dir)
    return total_bytes / (1024 * 1024)


def compute_llm_cost_per_paper(client, n_papers):
    """Average LLM tokens and cost per paper that worked.

    Tokens used on failed papers are included, so this is the cost
    for each successful paper.
    """
    if n_papers == 0:
        return {"avg_input_tokens": 0, "avg_output_tokens": 0, "llm_cost_per_paper": 0.0}
    avg_input = client.total_input_tokens / n_papers
    avg_output = client.total_output_tokens / n_papers
    cost = (avg_input * LLM_INPUT_RATE + avg_output * LLM_OUTPUT_RATE) / 1_000_000
    return {"avg_input_tokens": avg_input, "avg_output_tokens": avg_output,
            "llm_cost_per_paper": cost}


class GpuLogger:
    """Records GPU use with nvidia-smi while the extraction runs.

    If it is turned off or there is no GPU, the summary is all zeros.
    """

    EMPTY_SUMMARY = {"avg_util": 0.0, "peak_util": 0.0, "peak_mem_mib": 0.0}

    def __init__(self, log_file, enabled=True, interval_s=5):
        self.log_file = Path(log_file)
        self.enabled = enabled
        self.interval_s = interval_s
        self._proc = None
        self._fh = None

    def __enter__(self):
        if not self.enabled:
            return self
        if shutil.which("nvidia-smi") is None:
            logger.warning("nvidia-smi not found - skipping GPU logging")
            self.enabled = False
            return self
        self._fh = open(self.log_file, "w")
        self._proc = subprocess.Popen(
            ["nvidia-smi",
             "--query-gpu=timestamp,utilization.gpu,memory.used,memory.total",
             "--format=csv", "-l", str(self.interval_s)],
            stdout=self._fh, stderr=subprocess.DEVNULL,
        )
        return self

    def __exit__(self, *exc_info):
        if self._proc is not None:
            self._proc.terminate()
            self._proc.wait()
            self._proc = None
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        return False

    def summary(self):
        """Average and peak GPU use, and peak GPU memory."""
        if not self.enabled or not self.log_file.exists():
            return dict(self.EMPTY_SUMMARY)
        try:
            df = pd.read_csv(self.log_file, skipinitialspace=True)
            util_col = next(c for c in df.columns if "utilization.gpu" in c)
            mem_col = next(c for c in df.columns if "memory.used" in c)

            def numeric(col):
                return pd.to_numeric(df[col].astype(str).str.extract(r"([\d.]+)")[0],
                                     errors="coerce")
            utils, mems = numeric(util_col), numeric(mem_col)
            if utils.dropna().empty:
                return dict(self.EMPTY_SUMMARY)
            return {"avg_util": float(utils.mean()), "peak_util": float(utils.max()),
                    "peak_mem_mib": float(mems.max())}
        except Exception as e:
            logger.warning(f"Could not parse GPU log {self.log_file}: {e}")
            return dict(self.EMPTY_SUMMARY)


def write_cost_metrics(output_directory, folder_name, extractor, client,
                       all_successes, run_successes, total_api_cost, gpu_summary):
    """Save the cost numbers to cost_metrics.json.

    Disk space counts every paper that worked, including earlier runs.
    LLM, API and GPU cost only count this run.
    """
    storage_mb = compute_storage_footprint_mb(all_successes, extractor, folder_name)
    llm_cost = compute_llm_cost_per_paper(client, len(run_successes))
    api_cost_per_paper = total_api_cost / len(run_successes)

    metrics = {
        "extractor": folder_name,
        "papers_processed": len(all_successes),
        "papers_processed_this_run": len(run_successes),
        "storage_mb": storage_mb,
        "storage_mb_per_paper": storage_mb / len(all_successes),
        "api_cost_per_paper": api_cost_per_paper,
        **llm_cost,
        **gpu_summary,
    }
    metrics_path = output_directory / "cost_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info(f"GPU usage: avg {gpu_summary['avg_util']:.1f}%, "
                f"peak {gpu_summary['peak_util']:.1f}%, "
                f"peak memory {gpu_summary['peak_mem_mib']:.0f} MiB")
    logger.info(f"Storage footprint: {storage_mb:.2f} MB across {len(all_successes)} papers")
    logger.info(f"LLM cost per paper: ${llm_cost['llm_cost_per_paper']:.6f}; "
                f"API cost per paper: ${api_cost_per_paper:.6f}")
    logger.info(f"Saved cost metrics to {metrics_path}")
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--extractor", required=True, choices=EXTRACTORS,
                        help="PDF/XML extractor to use")
    parser.add_argument("--method", default="text", choices=["text", "image"],
                        help="ODE extraction method (default: text)")
    parser.add_argument("--pmids-file", type=Path, default=POSITIVE_PAPERS_PATH,
                        help="CSV/TSV with a 'PMID' column (default: "
                             "positive_papers.tsv, or $MIRADB_POSITIVE_PAPERS)")
    parser.add_argument("--no-gpu-log", action="store_true",
                        help="Turn off GPU logging")
    return parser.parse_args()


def main():
    args = parse_args()
    run_stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_file = setup_logging(run_stamp)

    folder_name = TM_FOLDER_NAMES.get(args.extractor, f"{args.extractor}_{args.method}")
    output_directory = BASE.join(folder_name)
    progress_file = output_directory / "extraction_progress_cost.csv"
    logger.info(f"Extracting with {folder_name}; progress in {progress_file}")

    pmids = load_pmids(args.pmids_file)
    logger.info(f"Loaded {len(pmids)} PMIDs from {args.pmids_file}")
    attempted, prior_successes = read_progress(progress_file)
    if attempted:
        logger.info(f"Found {len(attempted)} already attempted PMIDs")

    # Temperature 0.0 so the LLM gives the same answer each time.
    client = OpenAIClient(model=LLM_MODEL, temperature=0.0)
    try:
        pmid_to_download_mapping = get_pmid_pmc_download_mapping()
        run_successes = []
        total_api_cost = 0.0

        gpu = GpuLogger(output_directory / f"{folder_name}_gpu_log.csv",
                        enabled=not args.no_gpu_log)
        with gpu:
            for idx, pmid in enumerate(tqdm.tqdm(pmids)):
                if pmid in attempted:
                    logger.info(f"#{idx} PMID {pmid} already attempted, skipping")
                    continue
                try:
                    logger.info(f"#{idx} Processing PMID {pmid}")
                    output = get_template_model_from_pmid(
                        pmid=pmid, ode_extraction_method=args.method,
                        extractor=args.extractor,
                        pmid_to_download_mapping=pmid_to_download_mapping,
                        client=client)
                    tm, result, annotation_result, scenarios = \
                        unpack_pipeline_output(output)

                    if tm is None:
                        logger.warning(f"PMID {pmid}: no template model extracted")
                        record_progress(progress_file, pmid, "failed", "no_model_found")
                        continue

                    # Check the model is valid. This raises an error if it is not.
                    OdeModel(Model(tm), initialized=True)
                    save_with_intermediates(tm, result, pmid, folder_name,
                                            annotation_result=annotation_result,
                                            scenarios=scenarios)
                    if scenarios is not None:
                        logger.info(f"PMID {pmid}: saved {len(scenarios)} scenario(s)")
                    total_api_cost += getattr(result, "api_cost", 0.0) or 0.0
                    record_progress(progress_file, pmid, "success")
                    run_successes.append(pmid)
                    # Free memory, it builds up over many papers.
                    del tm, result, annotation_result, scenarios, output

                except Exception as e:
                    logger.warning(f"PMID {pmid}: extraction failed ({type(e).__name__}: {e})")
                    logger.debug("Extraction error details", exc_info=True)
                    record_progress(progress_file, pmid, "failed", f"{type(e).__name__}:{e}")
                finally:
                    gc.collect()

        llm_settings_file = output_directory / f"llm_settings_{run_stamp}.txt"
        client.save_client_usage(filepath=llm_settings_file)
        with open(llm_settings_file, "a") as f:
            f.write(f"\nPapers processed successfully this run: {len(run_successes)}")
            f.write(f"\nLog dump filename: {log_file}")
        logger.info(f"Saved LLM usage settings to {llm_settings_file}")

        if run_successes:
            write_cost_metrics(output_directory, folder_name, args.extractor, client,
                               all_successes=prior_successes | set(run_successes),
                               run_successes=run_successes,
                               total_api_cost=total_api_cost,
                               gpu_summary=gpu.summary())
        else:
            logger.warning("No papers extracted this run; leaving existing "
                           "cost_metrics.json unchanged")
    finally:
        client.close()


if __name__ == "__main__":
    main()
