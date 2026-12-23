import os
import json
import re

attack_method = "APGD"
attack_folder = ""
mode_pretrained = os.environ.get("MODE_PRETRAINED", "scratch++")

# scratch: at
# ssl: scratch
# at: ssl

models = [
     "medclip",
    #"entrep",
      #"biomedclip",
     #'rmedclip'
      ]
datasets = [
    #"entrep",
     "rsna"
    ]
epsilons = [
    0.03,
    #  0.05,
    #   0.08,
    #    0.1
       ]
modes = [
    "pre_transform", 
    "post_transform"
    ]

base_dir = os.environ.get("OUTPUT_DIR", "attack_results")


def _entrep_step(history_path, steps, restarts):
    # Older run_entrep_5.sh logs include initialization in each restart.
    first = None
    count = 0
    with open(history_path) as history:
        for count, line in enumerate(history, 1):
            index, margin = line.strip().split(",")
            if int(index) != count:
                raise ValueError(f"Unexpected evaluation index in {history_path}")
            step = (count - 1) % (steps + 1)
            if float(margin) < 0 and (first is None or step < first):
                first = step
    if count != restarts * (steps + 1):
        raise ValueError(f"Incomplete restart history in {history_path}")
    return first


def _legacy_pgd_step(data, history_path, budget):
    if os.path.isfile(history_path):
        with open(history_path) as history:
            for line in history:
                step, score = line.strip().split(",")
                if int(step) <= budget and float(score) < 0:
                    return int(step)
        if data.get("clean_pred") != data.get("adv_pred"):
            return budget
        return None
    if data.get("clean_pred") != data.get("adv_pred"):
        return budget
    if "clean_pred" in data:
        return None
    return data.get("success_evaluation")


def eval_attack(dir_path, idxs, attack_method):
    success = total_eval = count = 0
    l2 = 0.0
    match = re.search(r"_steps=(\d+)", os.path.basename(os.path.normpath(dir_path)))
    default_steps = int(match.group(1)) if match else 100
    for sample_id in idxs:
        sample = os.path.join(dir_path, str(sample_id))
        info_path = os.path.join(sample, "info.json")
        if not os.path.isfile(info_path):
            continue
        with open(info_path) as f:
            data = json.load(f)

        first = data.get("success_evaluation")
        if attack_method in {"PGD", "PGD_RR", "R-PGD", "RPGD", "APGD"}:
            budget = data.get("max_steps", data.get("steps", default_steps))
            if "max_steps" not in data:
                if "steps" in data and "restarts" in data:
                    first = _entrep_step(os.path.join(sample, "history.txt"), budget, data["restarts"])
                elif attack_method == "PGD":
                    first = _legacy_pgd_step(data, os.path.join(sample, "history.txt"), budget)
                elif first is not None:
                    raise ValueError(
                        f"{sample}: legacy {attack_method} counts model calls. "
                        "Rerun the attack to obtain optimization steps."
                    )
        else:
            budget = data.get("max_evaluation", 10000)

        succeeded = first is not None and 0 <= first <= budget
        success += int(succeeded)
        total_eval += first if succeeded else budget
        l2 += data.get("l2", 0)
        count += 1

    if not count:
        raise ValueError(f"No info.json records found in {dir_path}")
    return {
        "ASR(%)": round(success * 100 / count, 3),
        "L2": round(l2 / count, 2),
        "Query": round(total_eval / count, 2),  # Historical key for #Eval
    }


def main():
    for model in models:
        index_name = {"entrep": "entrepclip", "rmedclip": "biomedclip"}.get(model, model)
        index_path = f"evaluate_result/{index_name}_ssl_scratch_at.txt"
        with open(index_path) as f:
            idxs = [int(line.strip()) for line in f if line.strip()]
        for dataset in datasets:
            root = os.path.join(base_dir, model, mode_pretrained, dataset)
            for mode in modes:
                for eps in epsilons:
                    prefix = f"attack_name={attack_method}_mode={mode}_epsilon={eps}_"
                    for name in sorted(os.listdir(root)):
                        path = os.path.join(root, name)
                        if not name.startswith(prefix) or not os.path.isdir(path):
                            continue
                        metrics = eval_attack(path, idxs, attack_method)
                        print(f"{path} ASR={metrics['ASR(%)']}% | "
                              f"L2={metrics['L2']} | #Eval={metrics['Query']}")


if __name__ == "__main__":
    main()
