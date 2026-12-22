"""Package an explicit list of reproducibility artifacts, excluding data and base weights."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

CODE = ["requirements.txt", "math_task.py", "prepare_data.py", "collect_pairs.py", "train.py",
        "predict.py", "evaluate.py", "verify.py", "plot_reward.py", "pack.py", "tests/test_hw4.py"]
RUNS = ("base", "dpo", "dpo_beta", "grpo")
WEIGHTS = ("adapter_config.json", "adapter_model.safetensors")


def pack(filename, files, root=Path(".")):
    files = list(files)
    for name in files:
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    with ZipFile(filename, "w", compression=ZIP_DEFLATED) as out:
        for name in files:
            out.write(root / name, name)
    with ZipFile(filename) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"Bad ZIP: {filename}")
    print(hashlib.sha256(Path(filename).read_bytes()).hexdigest(), filename)


def results():
    files = ["runs/collection.json", "runs/evaluation.json", "experiments.csv", "reward_curve.png",
             "runs/dpo/pair_audit.json", "runs/grpo/rewards.jsonl", "runs/grpo/rollout_audit.json"]
    for name in RUNS:
        files += [f"runs/{name}/dev.jsonl", f"runs/{name}/dev_stats.json"]
        if name != "base":
            files.append(f"runs/{name}/training.json")
        if name != "dpo_beta":
            files += [f"test_answers_{name}.jsonl", f"runs/{name}/test_stats.json"]
        if name in ("dpo", "grpo"):
            files.append(f"runs/{name}/replay.jsonl")
    for mode in ("initial", "brief", "examples", "labels", "terse"):
        for folder in sorted((Path("runs") / mode).glob("*")):
            if (folder / "dev.jsonl").is_file():
                files += [str(folder / "dev.jsonl"), str(folder / "dev_stats.json")]
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["code", "dpo", "grpo", "results", "local"])
    target = parser.parse_args().target
    if target == "code":
        pack("hw4-colab.zip", CODE)
    elif target in ("dpo", "grpo"):
        pack(f"hw4-{target}.zip", WEIGHTS, Path("adapters") / target)
    elif target == "results":
        pack("hw4-results.zip", results())
    else:
        extras = [".gitignore", ".gitattributes", "README.md", "report.md",
                  "hw4-dpo.zip", "hw4-grpo.zip"]
        pack("hw4-local.zip", CODE + results() + extras)


if __name__ == "__main__":
    main()
