"""Command line entry point for the whole pipeline.

    python main.py <command> [--config configs/config.yaml] [--set key.sub=value ...]

Run ``python main.py -h`` for the list of commands (in pipeline order).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mammo.config import DENSITY_LETTERS, load_config  # noqa: E402


def _groups(args, cfg):
    """Detection groups: ``--density`` letters if given, otherwise ``all`` (pooled) or every density."""
    from mammo.detection import detection_groups

    return [d.upper() for d in args.density] if args.density else detection_groups(cfg)


def main(argv=None):
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=None, help="YAML config (default: configs/config.yaml)")
    common.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. --set detection.train.batch=4")

    parser = argparse.ArgumentParser(description="Lesion detection on mammograms (INbreast)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    dens = dict(nargs="+", choices=DENSITY_LETTERS, type=str.upper, help="per-density models for these densities (default: detection.pooled -> one model for all)")

    sub.add_parser("prepare", parents=[common], help="1. INbreast DICOM/XML/CSV -> PNG + metadata.json")
    sub.add_parser("split", parents=[common], help="2. patient-level stratified train/val/test split")
    p = sub.add_parser("roi-label", parents=[common], help="3. label breast boxes for the ROI model")
    p.add_argument("--mode", choices=["interactive", "auto"], default="interactive")
    p.add_argument("--n", type=int, default=None, help="number of images (default: roi.num_label_images)")
    p.add_argument("--relabel", nargs="+", default=None, metavar="ID", help="re-draw boxes for these image ids")
    sub.add_parser("roi-train", parents=[common], help="4. train the Faster R-CNN ROI model")
    sub.add_parser("roi-crop", parents=[common], help="5. crop all images to the breast ROI")
    sub.add_parser("density-build", parents=[common], help="6. build the density classification dataset")
    sub.add_parser("density-train", parents=[common], help="7. train YOLO11L-cls density classifier")
    p = sub.add_parser("density-eval", parents=[common], help="8. evaluate the density classifier")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p = sub.add_parser("det-build", parents=[common], help="9. build tiled detection datasets")
    p.add_argument("--density", **dens)
    p = sub.add_parser("det-train", parents=[common], help="10. train the YOLO detector(s)")
    p.add_argument("--density", **dens)
    p.add_argument("--stage", choices=["base", "abc"], default="base",
                   help="base = Table 2 params, abc = params found by the ABC search")
    p = sub.add_parser("external-cbis", parents=[common], help="convert CBIS-DDSM (Kaggle JPEG zip) for pre-training")
    p.add_argument("--zip", default="data/download/cbis_ddsm/cbis_ddsm.zip")
    p.add_argument("--csv-dir", default=None, help="folder with the CBIS csv files (default: read from the zip)")
    p = sub.add_parser("external-vindr", parents=[common], help="convert VinDr-Mammo (tools/fetch_vindr.py output)")
    p.add_argument("--raw", default="data/raw/VinDr")
    p.add_argument("--csv-dir", default="data/download/vindr_mammo")
    p = sub.add_parser("whole-build", parents=[common], help="9b. build the whole-breast (downscaled) dataset")
    p.add_argument("--pretrain", action="store_true", help="external datasets as train, INbreast val/test")
    p.add_argument("--sources", nargs="+", default=["cbis", "vindr"], help="external datasets for --pretrain")
    p = sub.add_parser("whole-train", parents=[common], help="10b. train the whole-breast detector")
    p.add_argument("--stage", choices=["base", "abc"], default="base")
    p.add_argument("--pretrain", action="store_true", help="train on the external pre-training set")
    p.add_argument("--init", default=None, help="fine-tune from these weights (e.g. models/detection/base/whole_pretrain.pt)")
    p = sub.add_parser("abc", parents=[common], help="11. ABC hyper-parameter search (then det-train --stage abc)")
    p.add_argument("--density", **dens)
    p.add_argument("--no-final-train", action="store_true", help="only search, do not train the final model")
    p = sub.add_parser("evaluate", parents=[common], help="12. test-set detection metrics")
    p.add_argument("--density", **dens)
    p.add_argument("--stages", nargs="+", default=["base", "abc"], choices=["base", "abc"])
    p.add_argument("--split", default="test", choices=["val", "test"])
    p = sub.add_parser("froc", parents=[common], help="image-level FROC: scan whole breasts tile by tile")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--stage", choices=["base", "abc"], default="base")
    p.add_argument("--weights", default=None,
                   help="tile detector weights (default: models/detection/<stage>/all.pt; 'none' = skip)")
    p.add_argument("--whole-weights", default=None,
                   help="whole-breast detector weights (default: models/detection/<stage>/whole.pt if "
                        "whole.enabled and present; 'none' = skip)")
    p.add_argument("--name", default=None, help="output file stem in results/ (default: froc_<split>)")
    p = sub.add_parser("predict", parents=[common], help="end-to-end inference on DICOM/PNG files")
    p.add_argument("--source", required=True, help="image file or directory")
    p.add_argument("--out", default=None, help="output directory (default: results/predictions)")
    p.add_argument("--stage", choices=["auto", "base", "abc"], default=None)

    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)

    if args.cmd == "prepare":
        from mammo.inbreast import prepare_inbreast
        prepare_inbreast(cfg)
    elif args.cmd == "split":
        from mammo.splits import make_splits
        make_splits(cfg)
    elif args.cmd == "roi-label":
        from mammo.roi import label_roi, relabel_roi
        if args.relabel:
            relabel_roi(cfg, args.relabel)
        else:
            label_roi(cfg, args.mode, args.n)
    elif args.cmd == "roi-train":
        from mammo.roi import train_roi
        train_roi(cfg)
    elif args.cmd == "roi-crop":
        from mammo.roi import crop_all
        crop_all(cfg)
    elif args.cmd == "density-build":
        from mammo.density import build_density_dataset
        build_density_dataset(cfg)
    elif args.cmd == "density-train":
        from mammo.density import train_density
        train_density(cfg)
    elif args.cmd == "density-eval":
        from mammo.density import evaluate_density
        evaluate_density(cfg, args.split)
    elif args.cmd == "det-build":
        from mammo.detection import build_detection_datasets
        build_detection_datasets(cfg, _groups(args, cfg))
    elif args.cmd == "det-train":
        from mammo.detection import train_detector
        for letter in _groups(args, cfg):
            train_detector(cfg, letter, args.stage)
    elif args.cmd == "external-cbis":
        from mammo.external import convert_cbis
        convert_cbis(cfg, args.zip, args.csv_dir)
    elif args.cmd == "external-vindr":
        from mammo.external import convert_vindr
        convert_vindr(cfg, args.raw, args.csv_dir)
    elif args.cmd == "whole-build":
        from mammo.whole import build_pretrain_dataset, build_whole_dataset
        if args.pretrain:
            build_pretrain_dataset(cfg, args.sources)
        else:
            build_whole_dataset(cfg)
    elif args.cmd == "whole-train":
        from mammo.whole import train_whole
        train_whole(cfg, args.stage, args.pretrain, args.init)
    elif args.cmd == "abc":
        from mammo.detection import train_detector
        from mammo.hpo import optimize_density
        for letter in _groups(args, cfg):
            result = optimize_density(cfg, letter)
            if not args.no_final_train and result["best_params"]:
                train_detector(cfg, letter, "abc", result["best_params"])
    elif args.cmd == "evaluate":
        from mammo.detection import evaluate_detectors
        evaluate_detectors(cfg, _groups(args, cfg), args.stages, args.split)
    elif args.cmd == "froc":
        from mammo.detection import POOLED, det_weights
        from mammo.evaluation import evaluate_images
        from mammo.whole import whole_enabled, whole_weights

        def pick(given, default):
            if given is not None:
                return None if given.lower() == "none" else given
            return default

        ww = whole_weights(cfg, args.stage)
        whole = pick(args.whole_weights, ww if whole_enabled(cfg) and ww.exists() else None)
        covers_all = whole is not None and set(cfg["whole"].get("classes", [])) >= set(cfg["inbreast"]["classes"])
        weights = pick(args.weights, None if covers_all else det_weights(cfg, POOLED, args.stage))
        evaluate_images(cfg, weights, args.split, args.name, whole)
    elif args.cmd == "predict":
        from mammo.pipeline import predict
        predict(cfg, args.source, args.out, args.stage)


if __name__ == "__main__":
    main()
