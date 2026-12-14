import os
import re

import pandas as pd


DATASET_ORDER = ["DLRSD", "iSAID", "LoveDA", "Potsdam", "uavid", "UDD5", "Vaihingen", "VDD"]
OUTPUT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
EXPERIMENTS = {
    "pcs_isaid": os.path.join(OUTPUT_ROOT, "pcs_isaid"),
    "pcs_dlrsd": os.path.join(OUTPUT_ROOT, "pcs_dlrsd"),
}


def clean_dataset_name(folder_name):
    """Convert eval-DLRSD_noslide to DLRSD."""
    match = re.search(r"eval-(.*?)_", folder_name)
    if match:
        return match.group(1)
    return folder_name.split("-")[-1].split("_")[0]


def extract_metrics_from_log(log_path):
    """Extract mIoU and mACC from the last copypaste line."""
    if not os.path.isfile(log_path):
        return None, None

    with open(log_path, "r", encoding="utf-8", errors="replace") as file:
        for line in reversed(file.readlines()):
            if "copypaste:" not in line or "mIoU" in line:
                continue
            match = re.search(
                r"copypaste:\s*([-+\d.]+),\s*([-+\d.]+),\s*([-+\d.]+),\s*([-+\d.]+)",
                line,
            )
            if match:
                return float(match.group(1)), float(match.group(3))
    return None, None


def generate_ordered_table(base_dir):
    """Read either Eval<iteration>/<dataset>/log.txt or eval-<dataset>/log.txt."""
    if not os.path.isdir(base_dir):
        return pd.DataFrame()

    eval_folders = [
        folder
        for folder in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, folder)) and folder.startswith("Eval")
    ]
    eval_folders.sort(
        key=lambda folder: int(re.findall(r"\d+", folder)[0])
        if re.findall(r"\d+", folder)
        else 0,
        reverse=True,
    )

    # The current eval.sh writes eval-<dataset> folders directly under the run directory.
    flat_layout = not eval_folders
    if flat_layout:
        eval_folders = [os.path.basename(base_dir)]
        eval_paths = [base_dir]
    else:
        eval_paths = [os.path.join(base_dir, folder) for folder in eval_folders]

    all_rows = []
    for eval_folder, eval_path in zip(eval_folders, eval_paths):
        iteration_match = [] if flat_layout else re.findall(r"\d+", eval_folder)
        iter_val = iteration_match[0] if iteration_match else "latest"
        row_dict = {("Metric", "Iteration"): iter_val}
        miou_list, macc_list = [], []

        if eval_path == base_dir and not iteration_match:
            dataset_folders = [
                folder
                for folder in os.listdir(eval_path)
                if folder.startswith("eval-")
                and os.path.isdir(os.path.join(eval_path, folder))
            ]
        else:
            dataset_folders = [
                folder
                for folder in os.listdir(eval_path)
                if os.path.isdir(os.path.join(eval_path, folder))
            ]

        for dataset_folder in dataset_folders:
            display_name = clean_dataset_name(dataset_folder)
            log_file = os.path.join(eval_path, dataset_folder, "log.txt")
            miou, macc = extract_metrics_from_log(log_file)
            if miou is not None:
                row_dict[(display_name, "mIoU")] = miou
                row_dict[(display_name, "mACC")] = macc
                miou_list.append(miou)
                macc_list.append(macc)

        if miou_list:
            row_dict[("Avg", "mIoU")] = sum(miou_list) / len(miou_list)
            row_dict[("Avg", "mACC")] = sum(macc_list) / len(macc_list)
        all_rows.append(row_dict)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    final_columns = [("Metric", "Iteration")]
    for dataset in DATASET_ORDER:
        if (dataset, "mIoU") in df.columns:
            final_columns.extend([(dataset, "mIoU"), (dataset, "mACC")])
    if ("Avg", "mIoU") in df.columns:
        final_columns.extend([("Avg", "mIoU"), ("Avg", "mACC")])

    df = df[final_columns]
    df.set_index(("Metric", "Iteration"), inplace=True)
    df.index.name = "Iter"
    return df


if __name__ == "__main__":
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 2000)

    for experiment_name, root_path in EXPERIMENTS.items():
        print(f"\n{experiment_name}:")
        result_df = generate_ordered_table(root_path)
        if not result_df.empty:
            print(result_df)
        else:
            print(f"No evaluation results found in {root_path}.")
