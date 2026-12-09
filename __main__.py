import argparse
import json
import math
from pathlib import Path

from .classification_workflow import ClassifierConfig, evaluate_classifier, train_classifier
from .data import CLASSES, SPLITS, prepare_ham
from .demo import run_demo
from .gan_workflow import GANConfig, evaluate_generation, generate_images, train_generator


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("Expected a nonnegative integer.")
    return parsed


def positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("Expected a finite positive number.")
    return parsed


def nonnegative_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("Expected a finite nonnegative number.")
    return parsed


def add_output(parser: argparse.ArgumentParser, default: Path | None = None) -> None:
    parser.add_argument("--out", type=Path, required=default is None, default=default)


def add_device(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")


def add_loading(parser: argparse.ArgumentParser, batch_size: int = 32) -> None:
    add_device(parser)
    parser.add_argument("--workers", type=nonnegative_int, default=0)
    parser.add_argument("--batch-size", type=positive_int, default=batch_size)


def add_seed(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=nonnegative_int, default=42)


def add_split(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--split", type=Path, required=True, help="Lesion-disjoint split CSV")


def add_augmentation(parser: argparse.ArgumentParser, required: bool = False) -> None:
    parser.add_argument(
        "--synthetic", type=Path, nargs="+", default=[], required=required,
        help="One or more synthetic.csv files produced by generate",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m dspggan", description="Evidential PGGAN and ConvNeXt")
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="Run a local smoke test on procedural shapes")
    add_output(demo, Path("runs/demo"))
    add_device(demo)
    add_seed(demo)
    demo.add_argument("--with-inception", action="store_true", help="Also exercise IS/FID with ImageNet weights")

    data = commands.add_parser("prepare-ham", help="Split HAM10000 by lesion ID")
    data.add_argument("--metadata", type=Path, required=True)
    data.add_argument("--images", type=Path, nargs="+", required=True, help="One or more image roots")
    protocol = data.add_mutually_exclusive_group()
    protocol.add_argument("--ratios", type=positive_float, nargs=3, default=(0.56, 0.14, 0.30))
    protocol.add_argument("--archived-split", type=Path, help="Use the archived image-level allocation CSV")
    add_output(data)
    add_seed(data)

    gan = commands.add_parser("train-gan", help="Train one progressive GAN for one minority class")
    add_split(gan)
    gan.add_argument("--label", choices=CLASSES, required=True)
    gan.add_argument("--variant", choices=("plain", "edl"), default="edl")
    gan.add_argument("--resolution", type=int, choices=(4, 8, 16, 32, 64, 128, 256), default=256)
    gan.add_argument("--width", type=positive_int, default=512)
    gan.add_argument("--latent-dim", type=positive_int, default=512)
    gan.add_argument("--epochs-per-stage", type=positive_int, default=30)
    gan.add_argument("--lr", type=positive_float, default=1e-4)
    gan.add_argument("--gradient-penalty", type=nonnegative_float, default=10.0)
    gan.add_argument("--drift", type=nonnegative_float, default=0.001)
    gan.add_argument("--consistency", type=nonnegative_float, default=1.0)
    gan.add_argument("--fade-fraction", type=nonnegative_float, default=0.5)
    add_output(gan)
    add_loading(gan)
    add_seed(gan)

    generate = commands.add_parser("generate", help="Export minority-class PNGs and a training manifest")
    generate.add_argument("--checkpoint", type=Path, required=True)
    generate.add_argument("--count", type=positive_int, required=True)
    generate.add_argument("--batch-size", type=positive_int, default=32)
    add_output(generate)
    add_device(generate)
    add_seed(generate)

    gan_eval = commands.add_parser("eval-gan", help="Compute Inception Score and FID")
    add_split(gan_eval)
    add_augmentation(gan_eval, required=True)
    gan_eval.add_argument("--real-split", choices=SPLITS, default="validation")
    gan_eval.add_argument("--limit", type=positive_int, help="Maximum images in each evaluation group")
    add_output(gan_eval)
    add_loading(gan_eval, batch_size=16)
    add_seed(gan_eval)

    classifier = commands.add_parser("train-cls", help="Train a ConvNeXt classifier")
    add_split(classifier)
    add_augmentation(classifier)
    classifier.add_argument("--variant", choices=("base", "dwam", "edl"), default="edl")
    classifier.add_argument("--architecture", choices=("base", "demo"), default="base")
    classifier.add_argument("--image-size", type=positive_int, default=224)
    classifier.add_argument("--epochs", type=positive_int, default=100)
    classifier.add_argument("--lr", type=positive_float, default=1e-4)
    classifier.add_argument("--weight-decay", type=nonnegative_float, default=0.05)
    classifier.add_argument("--kl-weight", type=nonnegative_float, default=1.0)
    classifier.add_argument("--kl-anneal-epochs", type=positive_int, default=10)
    classifier.add_argument("--pretrained", action="store_true", help="Initialize ConvNeXt-B from ImageNet")
    add_output(classifier)
    add_loading(classifier)
    add_seed(classifier)

    cls_eval = commands.add_parser("eval-cls", help="Evaluate a saved classifier on held-out images")
    add_split(cls_eval)
    cls_eval.add_argument("--checkpoint", type=Path, required=True)
    cls_eval.add_argument("--partition", choices=("validation", "test"), default="test")
    add_output(cls_eval)
    add_loading(cls_eval)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "demo":
            run_demo(args.out, args.device, args.seed, args.with_inception)
            print(args.out / "demo_summary.json")
        elif args.command == "prepare-ham":
            counts = prepare_ham(
                args.metadata, args.images, args.out, args.seed, tuple(args.ratios), args.archived_split,
            )
            print(json.dumps(counts, indent=2))
        elif args.command == "train-gan":
            if args.fade_fraction > 1:
                raise ValueError("--fade-fraction must be between 0 and 1.")
            config = GANConfig(
                resolution=args.resolution, width=args.width, latent_dim=args.latent_dim,
                epochs_per_stage=args.epochs_per_stage, batch_size=args.batch_size, lr=args.lr,
                gradient_penalty=args.gradient_penalty, drift=args.drift, consistency=args.consistency,
                fade_fraction=args.fade_fraction, workers=args.workers, seed=args.seed,
            )
            print(train_generator(args.split, args.label, args.variant, args.out, config, args.device))
        elif args.command == "generate":
            print(generate_images(args.checkpoint, args.count, args.out, args.batch_size, args.seed, args.device))
        elif args.command == "eval-gan":
            results = evaluate_generation(
                args.split, args.synthetic, args.real_split, args.out, args.batch_size,
                args.workers, args.limit, args.seed, args.device,
            )
            print(json.dumps(results, indent=2))
        elif args.command == "train-cls":
            if args.image_size < 32:
                raise ValueError("ConvNeXt requires --image-size of at least 32.")
            config = ClassifierConfig(
                architecture=args.architecture, image_size=args.image_size, epochs=args.epochs,
                batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
                kl_weight=args.kl_weight, kl_anneal_epochs=args.kl_anneal_epochs,
                pretrained=args.pretrained, workers=args.workers, seed=args.seed,
            )
            print(train_classifier(args.split, args.synthetic, args.variant, args.out, config, args.device))
        elif args.command == "eval-cls":
            metrics = evaluate_classifier(
                args.split, args.checkpoint, args.out, args.partition, args.batch_size, args.workers, args.device,
            )
            print(json.dumps(metrics, indent=2))
    except (ValueError, OSError, FloatingPointError) as failure:
        parser.exit(2, f"error: {failure}\n")


if __name__ == "__main__":
    main()
