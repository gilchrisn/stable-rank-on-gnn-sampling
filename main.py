"""
CLI entry point for the SRAS experiment framework.

Usage:
  python main.py baseline   --dataset Cora
  python main.py scaling    --dataset Cora --mode budget
  python main.py autopsy    --dataset Cora
  python main.py stress-test --dataset Cora
  python main.py iso-compute --dataset Cora --total-budget 10000
"""

import argparse
import sys
from src.config import config
from src.experiments.registry import ExperimentFactory


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GNN neighbor-sampling experiment framework")
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--device', type=str, default='auto')

    subparsers = parser.add_subparsers(dest='command', required=True)

    stress = subparsers.add_parser('stress-test', help='Starvation-mode (k=3) physics analysis')
    stress.add_argument('--dataset', required=True)

    base = subparsers.add_parser('baseline', help='SRAS vs Uniform comparison')
    base.add_argument('--dataset', required=True)
    base.add_argument('--model', default='GCN')
    base.add_argument('--budget', type=int, default=10)
    base.add_argument('--oracle', default='stable_rank')
    base.add_argument('--allocator', default='proportional')

    iso = subparsers.add_parser('iso-compute', help='Fixed total-edge-budget comparison')
    iso.add_argument('--dataset', required=True)
    iso.add_argument('--model', default='GCN')
    iso.add_argument('--total-budget', type=int, required=True)

    scale = subparsers.add_parser('scaling', help='Budget and depth sensitivity')
    scale.add_argument('--dataset', required=True)
    scale.add_argument('--mode', choices=['budget', 'depth'], default='budget')

    auto = subparsers.add_parser('autopsy', help='Diagnostic signal analysis')
    auto.add_argument('--dataset', required=True)

    return parser


def main():
    parser = create_parser()
    args = parser.parse_args()

    config.load_from_file(args.config)
    config.update_from_args(args)

    try:
        experiment = ExperimentFactory.create(args.command, args)
    except ValueError as e:
        print(f"error: {e}")
        sys.exit(1)

    experiment.setup()
    results = experiment.run()
    experiment.save_results(results)


if __name__ == "__main__":
    main()
