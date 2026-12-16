"""CleanRL-style PPO training loop and baseline training for Pyxis."""

from pyxis.train.config import TrainConfig
from pyxis.train.runner import TrainingRunner

TRAINING_RUNNER = TrainingRunner()
run_training = TRAINING_RUNNER.run

__all__ = ["TRAINING_RUNNER", "TrainConfig", "TrainingRunner", "run_training"]
