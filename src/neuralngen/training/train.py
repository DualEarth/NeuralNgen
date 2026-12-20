import argparse

from neuralngen.dataset import dataset_class
from neuralngen.models import NgenLSTM
from neuralngen.training.basetrainer import BaseTrainer, seed_all
from neuralngen.utils import Config


def build_trainer(cfg):
    cfg.validate()
    seed_all(cfg.seed)
    return BaseTrainer(cfg, NgenLSTM.from_config(cfg), dataset_class(cfg))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--resume", help="Previous epoch weights with matching .state.pt sidecar"
    )
    args = parser.parse_args()
    trainer = build_trainer(Config(args.config))
    print(f"Run directory {trainer.run_dir}")
    if args.resume:
        trainer.resume(args.resume)
    trainer.train()


if __name__ == "__main__":
    main()
