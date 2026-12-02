import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from signals import preprocess

BNCI_2A_CHANNELS = ['Fz', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'C5', 'C3', 'C1', 'Cz',
                    'C2', 'C4', 'C6', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'P1', 'Pz', 'P2', 'POz']
BNCI_2B_CHANNELS = ['C3', 'Cz', 'C4']


def channel_groups(names: list[str]) -> list[list[int]]:
    buckets: list[list[int]] = [[], [], [], []]
    for i, original in enumerate(names):
        name = original.strip('.').upper()
        numeric = re.search(r'(\d+)$', name)
        is_motor = name.startswith(('C', 'FC', 'CP'))
        if is_motor and numeric:
            index = 0 if int(numeric.group(1)) % 2 else 1
        elif is_motor and name.endswith('Z'):
            index = 2
        else:
            index = 3
        buckets[index].append(i)
    return [group for group in buckets if group]


def append_trial(records: list[dict], samples: np.ndarray, fs: float, cue: int,
                 label: int, subject: str, session: str, run: str,
                 blocked: list[tuple[int, int]] | None = None) -> bool:
    baseline_length = round(fs)
    length = round(4 * fs)
    left = cue - baseline_length
    right = cue + length
    if left < 0 or right > samples.shape[1]:
        return False
    if blocked and any(left < end and right > start for start, end in blocked):
        return False
    baseline = samples[:, left:cue]
    epoch = samples[:, cue:right]
    if not np.isfinite(baseline).all() or not np.isfinite(epoch).all():
        return False
    records.append({'epoch': preprocess(epoch, fs), 'baseline': preprocess(baseline, fs),
                    'label': int(label), 'subject': subject, 'session': session, 'run': run})
    return True


def read_bnci(path: Path, dataset: str) -> tuple[list[dict], list[str], float]:
    pattern = r'^A(\d{2})([TE])\.mat$' if dataset == 'iv2a' else r'^B(\d{2})([TE])\.mat$'
    match = re.fullmatch(pattern, path.name, flags=re.IGNORECASE)
    if not match:
        raise ValueError('BNCI filename must identify subject and T/E session')
    subject = f'{dataset}-{match.group(1)}'
    session = match.group(2).upper()
    channels = BNCI_2A_CHANNELS if dataset == 'iv2a' else BNCI_2B_CHANNELS
    cue_offset = 2 if dataset == 'iv2a' else 3
    classes = 4 if dataset == 'iv2a' else 2
    contents = loadmat(path, simplify_cells=True)
    runs = contents['data']
    if isinstance(runs, dict):
        runs = [runs]
    records: list[dict] = []
    sampling_rate = None
    for number, run in enumerate(runs):
        fs = float(run['fs'])
        if sampling_rate is not None and fs != sampling_rate:
            raise ValueError('Inconsistent sampling rate')
        sampling_rate = fs
        trial = np.atleast_1d(run['trial']).astype(int)
        labels = np.atleast_1d(run['y']).astype(int)
        artifacts = np.atleast_1d(run['artifacts']).astype(int)
        if not len(trial):
            continue
        if len(trial) != len(labels) or len(trial) != len(artifacts):
            raise ValueError('Trial metadata is inconsistent')
        data = np.asarray(run['X'], dtype=np.float64)[:, :len(channels)].T
        for onset, label, artifact in zip(trial, labels, artifacts):
            if artifact or not 1 <= label <= classes:
                continue
            cue = int(onset) - 1 + round(cue_offset * fs)
            append_trial(records, data, fs, cue, int(label) - 1, subject, session, str(number))
    if sampling_rate is None:
        raise ValueError('No recordings found')
    return records, channels, sampling_rate


def read_physionet(path: Path, classes: int) -> tuple[list[dict], list[str], float]:
    import mne

    match = re.fullmatch(r'S(\d{3})R(\d{2})\.edf', path.name, flags=re.IGNORECASE)
    if not match:
        raise ValueError('PhysioNet EDF filename must have the form S001R04.edf')
    run = int(match.group(2))
    hand_runs = {4, 8, 12}
    feet_runs = {6, 10, 14}
    if run not in hand_runs | feet_runs or (classes == 2 and run not in hand_runs):
        raise ValueError('Only appropriate imagined-movement runs may be used')
    raw = mne.io.read_raw_edf(path, preload=True, verbose='ERROR')
    fs = float(raw.info['sfreq'])
    data = raw.get_data(picks='eeg')
    names = [raw.ch_names[i].strip('.') for i in mne.pick_types(raw.info, eeg=True)]
    records: list[dict] = []
    descriptions = raw.annotations.description
    onsets = raw.annotations.onset
    durations = raw.annotations.duration
    for index in range(1, len(onsets)):
        event = descriptions[index]
        if event not in ('T1', 'T2') or descriptions[index - 1] != 'T0':
            continue
        if durations[index - 1] < 1 or durations[index] < 4:
            continue
        if onsets[index - 1] + durations[index - 1] < onsets[index] - 1 / fs:
            continue
        label = (0 if event == 'T1' else 1) + (2 if run in feet_runs else 0)
        append_trial(records, data, fs, round(onsets[index] * fs), label,
                     'eegmmidb-' + match.group(1), '0', str(run))
    return records, names, fs


def read_moabb(dataset: str, subjects: list[int]) -> tuple[list[dict], list[str], float]:
    import mne
    from moabb import datasets

    dataset_type = {'openbmi': 'Lee2019_MI', 'highgamma': 'Schirrmeister2017'}[dataset]
    kwargs = {'train_run': True, 'test_run': True} if dataset == 'openbmi' else {}
    source = getattr(datasets, dataset_type)(**kwargs)
    if dataset == 'highgamma':
        names_to_label = {'left_hand': 0, 'right_hand': 1, 'feet': 2, 'rest': 3}
    else:
        names_to_label = {'left_hand': 0, 'right_hand': 1}
    lookup = {source.event_id[name]: label for name, label in names_to_label.items()}
    records: list[dict] = []
    names = None
    fs = None
    for subject in subjects:
        data = source.get_data(subjects=[subject])[subject]
        for session, runs in data.items():
            for run, raw in runs.items():
                picks = mne.pick_types(raw.info, eeg=True, exclude=[])
                current_names = [raw.ch_names[i] for i in picks]
                current_fs = float(raw.info['sfreq'])
                if names is not None and (current_names != names or current_fs != fs):
                    raise ValueError('Channel order or sampling rate differs across recordings')
                names, fs = current_names, current_fs
                samples = raw.get_data(picks=picks)
                events = mne.find_events(raw, shortest_event=1, verbose='ERROR')
                bad = [(round((onset - raw.first_time) * fs), round((onset + duration - raw.first_time) * fs))
                       for onset, duration, description in zip(raw.annotations.onset, raw.annotations.duration,
                                                               raw.annotations.description)
                       if description.lower().startswith(('bad', 'edge'))]
                for event in events:
                    if event[2] not in lookup:
                        continue
                    cue = int(event[0] - raw.first_samp + round(source.interval[0] * fs))
                    append_trial(records, samples, fs, cue, lookup[event[2]],
                                 f'{dataset}-{subject:03d}', str(session), str(run), bad)
    if names is None or fs is None:
        raise ValueError('No recordings found')
    return records, names, fs


def write_prepared(records: list[dict], names: list[str], fs: float, dataset: str,
                   output: Path, settings_path: Path, classes: int) -> None:
    if not records:
        raise ValueError('No valid trials with a one-second pre-cue baseline')
    np.savez_compressed(output, epochs=np.stack([r['epoch'] for r in records]),
                        baselines=np.stack([r['baseline'] for r in records]),
                        labels=np.array([r['label'] for r in records], dtype=np.int64),
                        subjects=np.array([r['subject'] for r in records]),
                        sessions=np.array([r['session'] for r in records]),
                        runs=np.array([r['run'] for r in records]),
                        channel_names=np.array(names), sampling_rate=np.array(fs))
    template = json.loads(Path(__file__).with_name('settings.json').read_text())
    template.update({'groups': channel_groups(names), 'sampling_rate': fs, 'classes': classes})
    template['provenance']['groups'] = 'engineering default from channel-name laterality, not paper montage'
    template['provenance']['sampling_rate'] = 'input recording'
    template['provenance']['classes'] = 'dataset task'
    template['provenance']['dataset'] = dataset
    settings_path.write_text(json.dumps(template, indent=2) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=['iv2a', 'iv2b', 'physionet', 'openbmi', 'highgamma'])
    parser.add_argument('--files', nargs='+', type=Path, default=[])
    parser.add_argument('--subjects', nargs='+', type=int, default=[])
    parser.add_argument('--classes', type=int, choices=[2, 4], default=2)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--settings', type=Path, required=True)
    args = parser.parse_args()
    records: list[dict] = []
    names = None
    fs = None
    if args.dataset in ('openbmi', 'highgamma'):
        if not args.subjects or args.files:
            parser.error('MOABB datasets require --subjects and do not accept --files')
        records, names, fs = read_moabb(args.dataset, args.subjects)
        classes = 2 if args.dataset == 'openbmi' else 4
    else:
        if not args.files or args.subjects:
            parser.error('This dataset requires --files and does not accept --subjects')
        classes = 4 if args.dataset == 'iv2a' else (args.classes if args.dataset == 'physionet' else 2)
        for path in args.files:
            if args.dataset == 'physionet':
                part, current_names, current_fs = read_physionet(path, classes)
            else:
                part, current_names, current_fs = read_bnci(path, args.dataset)
            if names is not None and (names != current_names or fs != current_fs):
                raise ValueError('Input files have inconsistent channels or sampling rates')
            names, fs = current_names, current_fs
            records.extend(part)
    write_prepared(records, names, fs, args.dataset, args.output, args.settings, classes)


if __name__ == '__main__':
    main()
