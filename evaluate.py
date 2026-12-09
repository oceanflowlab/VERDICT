"""Evaluate VERDICT from archived evidence, prediction shards, or explicit frame references."""
import argparse
import json
import sys
from pathlib import Path

from run import DEFAULT_INPUTS, ROOT

sys.path.insert(0, str(ROOT / "src"))
from evaluation import compare, evaluate, records, score, three_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, nargs="?", help="Input archive (default: data/verdict-inputs.zip)")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--setting", help="Evaluate one setting, e.g. hc-v1/TA_STCAT or vid/CG_STCAT")
    selection.add_argument("--inter", action="store_true", help="Replay all VidSTG interrogative pairs in the archive")
    parser.add_argument("--predictions", type=Path, nargs="+", help="Fresh prediction JSONL shards")
    parser.add_argument("--three-input", action="store_true", help="Also replay the HC v1 three-input experiment")
    parser.add_argument("--output", type=Path, help="Write the evaluation report as JSON")
    parser.add_argument("--annotations", type=Path, help="Local benchmark annotation directory (see README.md)")
    group = parser.add_argument_group("evaluation with explicit frame references")
    group.add_argument("--references", type=Path, help="Frame-reference JSONL or JSONL.GZ")
    group.add_argument("--dataset", choices=["hc", "vid", "hc-v1"])
    group.add_argument("--expected", type=int, help="Override the expected sample count")
    args = parser.parse_args()

    if args.references is not None:
        if not args.predictions or not args.dataset:
            parser.error("--references requires --predictions and --dataset")
        if args.bundle or args.setting or args.inter or args.three_input or args.annotations:
            parser.error("--references cannot be combined with archive evaluation options")
        counts = {"hc": 2000, "vid": 5693, "hc-v1": 1160}
        expected = args.expected if args.expected is not None else counts[args.dataset]
        report = score(records(args.predictions), records([args.references]), args.dataset, expected)
        print(json.dumps(report, indent=2))
    else:
        if args.dataset or args.expected is not None:
            parser.error("--dataset and --expected require --references")
        if args.predictions and not args.setting:
            parser.error("--predictions requires --setting or --references")
        bundle = args.bundle or DEFAULT_INPUTS
        fresh = records(args.predictions) if args.predictions else None
        settings, paper = evaluate(bundle, args.setting, fresh, args.annotations, inter=args.inter)
        report = dict(settings=settings, comparison=compare(settings, paper))
        if "literature" in paper:
            report.update(literature=paper["literature"], literature_sources=paper["literature_sources"])
        if args.three_input:
            report["three_input"] = three_input(bundle, args.annotations)
            print("HC v1 three-input:", report["three_input"])
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
