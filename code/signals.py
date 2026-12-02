from pathlib import Path

import numpy as np
from scipy import signal
from torch.utils.data import Dataset


def preprocess(data: np.ndarray, sampling_rate: float) -> np.ndarray:
    x = np.asarray(data, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('Expected finite channels by samples')
    if sampling_rate <= 100:
        raise ValueError('Sampling rate must exceed twice the notch frequency')
    sos = signal.butter(4, [4, 40], btype='bandpass', fs=sampling_rate, output='sos')
    x = signal.sosfiltfilt(sos, x, axis=-1)
    b, a = signal.iirnotch(50, 30, fs=sampling_rate)
    x = signal.filtfilt(b, a, x, axis=-1)
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    return ((x - mean) / np.maximum(std, 1e-8)).astype(np.float32)


def band_envelopes(data: np.ndarray, sampling_rate: float) -> np.ndarray:
    x = np.asarray(data, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all() or sampling_rate <= 60:
        raise ValueError('Invalid signal or sampling rate')
    envelopes = []
    for low, high in ((8, 13), (13, 30)):
        sos = signal.butter(4, [low, high], btype='bandpass', fs=sampling_rate, output='sos')
        filtered = signal.sosfiltfilt(sos, x, axis=-1)
        envelopes.append(np.abs(signal.hilbert(filtered, axis=-1)))
    return np.stack(envelopes).astype(np.float32)


def descriptor(baseline: np.ndarray, sampling_rate: float, groups: list[list[int]]) -> np.ndarray:
    x = np.asarray(baseline, dtype=np.float64)
    validate_groups(groups, x.shape[0])
    if x.ndim != 2 or x.shape[1] < int(sampling_rate) or not np.isfinite(x).all():
        raise ValueError('Baseline must contain at least one second of finite context')
    power = band_envelopes(x, sampling_rate) ** 2
    band_power = [power[band, group].mean() for group in groups for band in range(2)]
    covariance = np.cov(x)
    upper = covariance[np.triu_indices(x.shape[0])]
    return np.concatenate([np.asarray(band_power), upper]).astype(np.float32)


def validate_groups(groups: list[list[int]], channels: int) -> None:
    indices = [channel for group in groups for channel in group]
    if not groups or any(not group for group in groups) or sorted(indices) != list(range(channels)):
        raise ValueError('Groups must partition all channels exactly once')


class EpochDataset(Dataset):
    def __init__(self, path: str | Path, groups: list[list[int]], sampling_rate: float):
        with np.load(path, allow_pickle=False) as archive:
            x = np.asarray(archive['epochs'], dtype=np.float32)
            baseline = np.asarray(archive['baselines'], dtype=np.float32)
            labels = np.asarray(archive['labels'], dtype=np.int64)
            subjects = np.asarray(archive['subjects']).astype(str)
            if 'sampling_rate' in archive and float(archive['sampling_rate']) != sampling_rate:
                raise ValueError('Sampling rate does not match input archive')
        if x.ndim != 3 or baseline.ndim != 3 or len(x) != len(baseline):
            raise ValueError('Invalid epoch or baseline array')
        if len(labels) != len(x) or len(subjects) != len(x) or x.shape[1] != baseline.shape[1]:
            raise ValueError('Inconsistent metadata')
        if not np.isfinite(x).all() or not np.isfinite(baseline).all():
            raise ValueError('Non-finite data')
        validate_groups(groups, x.shape[1])
        self.epochs = x
        self.baselines = baseline
        self.labels = labels
        self.subjects = subjects
        self.groups = groups
        self.sampling_rate = sampling_rate

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict:
        x = self.epochs[index]
        return {
            'epoch': x,
            'baseline': self.baselines[index],
            'descriptor': descriptor(self.baselines[index], self.sampling_rate, self.groups),
            'envelopes': band_envelopes(x, self.sampling_rate),
            'label': int(self.labels[index]),
            'subject': str(self.subjects[index]),
        }


def split_subjects(subjects: np.ndarray, held_out: str) -> tuple[np.ndarray, np.ndarray]:
    subjects = np.asarray(subjects).astype(str)
    test = np.flatnonzero(subjects == held_out)
    train = np.flatnonzero(subjects != held_out)
    if not len(test) or not len(train):
        raise ValueError('Both source and target subjects must be present')
    return train, test
