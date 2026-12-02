import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from torch import Tensor, nn
from torch.utils.data import DataLoader, Subset

from network import MotorModel, factor_mask, mask_input, masked_loss, patch_targets
from signals import EpochDataset, split_subjects


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def class_metrics(actual: np.ndarray, predicted: np.ndarray, classes: int) -> dict[str, float]:
    y = np.asarray(actual)
    p = np.asarray(predicted)
    if y.shape != p.shape or y.ndim != 1 or not y.size:
        raise ValueError('Expected nonempty aligned predictions')
    if np.any(y < 0) or np.any(y >= classes) or np.any(p < 0) or np.any(p >= classes):
        raise ValueError('Class index out of range')
    accuracy = float(np.mean(y == p))
    f1 = []
    for cls in range(classes):
        tp = np.sum((y == cls) & (p == cls))
        fp = np.sum((y != cls) & (p == cls))
        fn = np.sum((y == cls) & (p != cls))
        denominator = 2 * tp + fp + fn
        f1.append(float(2 * tp / denominator) if denominator else 0.0)
    return {'accuracy': accuracy, 'macro_f1': float(np.mean(f1)),
            'chance_adjusted_accuracy': (accuracy - 1 / classes) / (1 - 1 / classes)}


def paired_comparison(first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or len(a) < 2:
        raise ValueError('Expected aligned subject or fold observations')
    delta = a - b
    if np.all(delta == 0):
        pvalue = 1.0
    else:
        pvalue = float(wilcoxon(a, b, alternative='two-sided').pvalue)
    sd = float(np.std(delta, ddof=1))
    return {'pvalue': pvalue, 'mean_difference': float(delta.mean()),
            'paired_standardized_difference': float(delta.mean() / sd) if sd else float('nan')}


def holm_adjust(pvalues: list[float]) -> list[float]:
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid p-values')
    order = np.argsort(p)
    corrected = np.empty_like(p)
    previous = 0.0
    for rank, index in enumerate(order):
        previous = max(previous, min(1.0, (len(p) - rank) * p[index]))
        corrected[index] = previous
    return corrected.tolist()


def save_state(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer,
               epoch: int, seed: int, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    payload = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
               'epoch': epoch, 'seed': seed, 'config': config,
               'torch_rng': torch.get_rng_state(), 'numpy_rng': np.random.get_state(),
               'python_rng': random.getstate()}
    if torch.cuda.is_available():
        payload['cuda_rng'] = torch.cuda.get_rng_state_all()
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_state(path: Path, model: nn.Module, optimizer: torch.optim.Optimizer) -> dict:
    state = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['torch_rng'])
    np.random.set_state(state['numpy_rng'])
    random.setstate(state['python_rng'])
    if 'cuda_rng' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state


def move(batch: dict, device: torch.device) -> dict:
    return {key: value.to(device) if isinstance(value, Tensor) else value for key, value in batch.items()}


def run_epoch(model: MotorModel, loader: DataLoader, optimizer: torch.optim.Optimizer,
              stage: str, device: torch.device, ratio: float) -> float:
    model.train()
    total = 0.0
    count = 0
    for raw in loader:
        batch = move(raw, device)
        optimizer.zero_grad(set_to_none=True)
        if stage == 'pretrain':
            target = patch_targets(batch['envelopes'], model.groups, model.patch)
            mask = factor_mask(tuple(target.shape), ratio, device)
            visible = mask_input(batch['epoch'], mask, model.groups, model.patch)
            predicted = model.reconstruct(visible, batch['descriptor'])
            loss = masked_loss(predicted, target, mask)
        elif stage == 'finetune':
            loss = nn.functional.cross_entropy(model(batch['epoch'], batch['descriptor']), batch['label'])
        else:
            raise ValueError('Unknown training stage')
        if not torch.isfinite(loss):
            raise ValueError('Non-finite loss')
        loss.backward()
        optimizer.step()
        total += float(loss.detach()) * len(batch['label'])
        count += len(batch['label'])
    if not count:
        raise ValueError('Empty training set')
    return total / count


@torch.no_grad()
def evaluate(model: MotorModel, loader: DataLoader, device: torch.device, classes: int) -> dict[str, float]:
    model.eval()
    actual = []
    predicted = []
    for raw in loader:
        batch = move(raw, device)
        actual.extend(batch['label'].cpu().tolist())
        predicted.extend(model(batch['epoch'], batch['descriptor']).argmax(dim=-1).cpu().tolist())
    return class_metrics(np.array(actual), np.array(predicted), classes)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('data')
    parser.add_argument('held_out')
    parser.add_argument('output')
    parser.add_argument('--stage', choices=['pretrain', 'finetune'], required=True)
    parser.add_argument('--initial-state')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    set_seed(config['seed'])
    dataset = EpochDataset(args.data, config['groups'], config['sampling_rate'])
    if np.any(dataset.labels < 0) or np.any(dataset.labels >= config['classes']):
        raise ValueError('Input labels do not match the configured classes')
    train, test = split_subjects(dataset.subjects, args.held_out)
    train_loader = DataLoader(Subset(dataset, train), batch_size=config['batch_size'], shuffle=True)
    test_loader = DataLoader(Subset(dataset, test), batch_size=config['batch_size'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MotorModel(config['groups'], dataset.epochs.shape[1], config['patch'],
                       config['classes'], config['width'], config['depth']).to(device)
    stage = config[args.stage]
    optimizer = torch.optim.AdamW(model.parameters(), lr=stage['learning_rate'], weight_decay=stage['weight_decay'])
    if args.initial_state:
        state = torch.load(args.initial_state, map_location=device, weights_only=False)
        model.load_state_dict(state['model'])
        if state['config'].get('held_out') != args.held_out:
            raise ValueError('Initial state belongs to a different held-out subject')
    config['held_out'] = args.held_out
    for epoch in range(stage['epochs']):
        run_epoch(model, train_loader, optimizer, args.stage, device, config['mask_ratio'])
    save_state(Path(args.output), model, optimizer, stage['epochs'], config['seed'], config)
    if args.stage == 'finetune':
        metrics = evaluate(model, test_loader, device, config['classes'])
        Path(args.output + '.metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')


if __name__ == '__main__':
    main()
