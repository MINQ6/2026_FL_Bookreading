import argparse
from pathlib import Path


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def setup_parse_args():
    parser = argparse.ArgumentParser(description="Federated Learning Main Script")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/fedavg.yaml",
        help="Path to the configuration file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--num_global_rounds",
        type=int,
        default=100,
        help="Number of global rounds for training.",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="GPU device id to use.",
    )
    args = parser.parse_args()
    return args

def server_parse_args():
    parser = argparse.ArgumentParser(description="Federated Learning Main Script")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/fedavg.yaml",
        help="Path to the configuration file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--num_global_rounds",
        type=int,
        default=100,
        help="Number of global rounds for training.",
    )
    parser.add_argument(
        "--current_round",
        type=int,
        default=1,
        help="Current global round for training.",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="GPU device id to use.",
    )
    parser.add_argument(
        "--remove_source",
        type=str2bool,
        default=True,
        help="Whether to remove source client model files after aggregation.",
    )
    args = parser.parse_args()
    return args


def client_parse_args():
    parser = argparse.ArgumentParser(description="Federated Learning Main Script")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/fedavg.yaml",
        help="Path to the configuration file.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--num_global_rounds",
        type=int,
        default=100,
        help="Number of global rounds for training.",
    )
    parser.add_argument(
        "--current_round",
        type=int,
        default=1,
        help="Current global round for training.",
    )
    parser.add_argument(
        "--client_id",
        type=int,
        default=1,
        help="Current global round for training.",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="GPU device id to use.",
    )
    args = parser.parse_args()
    return args