"""
Hi-C Foundation Model - Main Entry Point
===========================================
Usage:
    python run.py                       # train + evaluate + inference
    python run.py --eval-only DIR       # evaluate existing model
    python run.py --infer-only DIR      # inference only
"""

import argparse
import os
import json

from config import Config
from train import train
from evaluate import evaluate_model, plot_training_curves
from inference import run_full_inference


def main():
    parser = argparse.ArgumentParser(description='Hi-C Foundation Model')
    parser.add_argument('--eval-only', type=str, default=None)
    parser.add_argument('--infer-only', type=str, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--mask-ratio', type=float, default=None)
    parser.add_argument('--window-size', type=int, default=None)
    parser.add_argument('--resolution', type=int, default=None)
    parser.add_argument('--num-cell-lines', type=int, default=None)
    parser.add_argument('--train-chroms', nargs='+', default=None)
    parser.add_argument('--val-chroms', nargs='+', default=None)
    args = parser.parse_args()

    cfg = Config()

    if args.epochs: cfg.training.num_epochs = args.epochs
    if args.batch_size: cfg.training.batch_size = args.batch_size
    if args.lr: cfg.training.learning_rate = args.lr
    if args.mask_ratio: cfg.mlm.mask_ratio = args.mask_ratio
    if args.window_size:
        cfg.data.window_size = args.window_size
        cfg.model.max_bins = args.window_size
    if args.resolution: cfg.data.resolution = args.resolution
    if args.num_cell_lines:
        cfg.data.num_cell_lines = args.num_cell_lines
        cfg.model.num_cell_lines = args.num_cell_lines
    if args.train_chroms: cfg.data.train_chroms = args.train_chroms
    if args.val_chroms: cfg.data.val_chroms = args.val_chroms

    def _get_model_path(exp_dir):
        p = os.path.join(exp_dir, 'best_model.pt')
        return p if os.path.exists(p) else os.path.join(exp_dir, 'final_model.pt')

    def _load_cfg(exp_dir):
        cp = os.path.join(exp_dir, 'config.json')
        return Config.load(cp) if os.path.exists(cp) else cfg

    if args.infer_only:
        c = _load_cfg(args.infer_only)
        run_full_inference(c, _get_model_path(args.infer_only),
                           os.path.join(args.infer_only, 'inference'))
    elif args.eval_only:
        c = _load_cfg(args.eval_only)
        evaluate_model(c, _get_model_path(args.eval_only),
                       os.path.join(args.eval_only, 'eval'))
    else:
        exp_dir, model, history = train(cfg)
        plot_training_curves(history, os.path.join(exp_dir, 'training_curves.png'))
        evaluate_model(cfg, _get_model_path(exp_dir), os.path.join(exp_dir, 'eval'))
        run_full_inference(cfg, _get_model_path(exp_dir),
                           os.path.join(exp_dir, 'inference'))


if __name__ == '__main__':
    main()
