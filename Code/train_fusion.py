"""Cache frozen evidence and train and evaluate a residual fusion network."""
import argparse
import csv
import fcntl
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from dataset import index_split, read_mask, read_rgb, SPLIT_COUNTS
from directional import ChangeFormerMasks
from evaluation import checkpoint_digest
from fusion_model import CHANNELS, MODEL_VERSION, ResidualFusionNet, fusion_loss
from instance_segmentation import load_rfdetr, rfdetr_confidence_map
from metrics import ChangeMetrics
from run_utils import ROOT, DATASET, create_run, write_json

THRESHOLDS = np.arange(1, 20, dtype=np.float32) / 20
BUILDINGS = ROOT / 'Models/BuildingInstances'


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def grid(values, size, mode='bilinear'):
    tensor = torch.as_tensor(np.asarray(values).copy(), dtype=torch.float32)
    if tensor.ndim == 2:
        tensor = tensor[None]
    return F.interpolate(tensor[None], size=(size, size), mode=mode,
                         **({'align_corners': False} if mode == 'bilinear' else {}))[0].numpy()


def select(dataset, train_count, cal_count, eval_count, seed):
    rng = np.random.default_rng(seed)
    train, missing, _ = index_split(dataset, 'train')
    val, missing_val, _ = index_split(dataset, 'val')
    if any(missing.values()) or any(missing_val.values()):
        raise ValueError('Dataset has incomplete pairs')
    if not (1 <= train_count <= len(train) and min(cal_count, eval_count) >= 1
            and cal_count + eval_count <= len(val)):
        raise ValueError('Choose positive counts within the training and validation splits')
    train = [train[i] for i in rng.choice(len(train), train_count, replace=False)]
    val = [val[i] for i in rng.choice(len(val), cal_count + eval_count, replace=False)]
    return {'train': train, 'calibration': val[:cal_count], 'evaluation': val[cal_count:]}


def cache_path(directory, group, sample):
    return directory / 'cache' / group / f'{sample.sample_id}.npz'


def prepare(directory, groups, args, adapter, config, previous_seconds=0.):
    started = perf_counter()
    total = sum(map(len, groups.values()))
    pending = {group: [sample for sample in samples
                       if not cache_path(directory, group, sample).is_file()]
               for group, samples in groups.items()}
    cached = total - sum(map(len, pending.values()))
    timing = {'pairs': cached, 'changeformer_seconds': 0., 'rfdetr_seconds': 0., 'io_seconds': 0.}
    if cached:
        timing.update(resumed_pairs=cached, previous_seconds=previous_seconds)
        print(f'Reusing {cached}/{total} cached pairs', flush=True)
    if cached == total:
        timing_path = directory / 'cache-timing.json'
        if timing_path.is_file():
            return json.loads(timing_path.read_text())
        timing.update(seconds=previous_seconds, seconds_per_pair=previous_seconds / total)
        return timing
    processor, detector = load_rfdetr(BUILDINGS, args.device)
    detector.requires_grad_(False)
    with adapter.session() as worker:
        config['actual_devices'] = {'changeformer': worker.device, 'rfdetr': str(next(detector.parameters()).device)}
        write_json(directory / 'config.json', config)
        for group, samples in pending.items():
            (directory / 'cache' / group).mkdir(parents=True, exist_ok=True)
            for sample in samples:
                tick = perf_counter()
                before, after = read_rgb(sample.before), read_rgb(sample.after)
                rgb = np.concatenate([np.asarray(image.resize((args.size, args.size), Image.Resampling.BILINEAR)).transpose(2, 0, 1)
                                      for image in (before, after)]) / 127.5 - 1
                labels = np.stack((read_mask(sample.new, 'label1'), read_mask(sample.demolished, 'label2')))
                target = grid(labels, args.size, 'nearest')
                binary = grid(read_mask(sample.binary), args.size, 'nearest')[0]
                timing['io_seconds'] += perf_counter() - tick
                tick = perf_counter()
                probabilities = worker.predict_probabilities(before, after)
                timing['changeformer_seconds'] += perf_counter() - tick
                tick = perf_counter()
                buildings = np.stack([rfdetr_confidence_map(image, processor, detector, args.size)
                                      for image in (before, after)])
                sync(next(detector.parameters()).device)
                timing['rfdetr_seconds'] += perf_counter() - tick
                tick = perf_counter()
                features = np.concatenate((rgb, grid(probabilities, args.size), buildings)).astype(np.float16)
                values = {'features': features, 'target': target.astype(np.uint8), 'binary': binary.astype(np.uint8)}
                if group != 'train':
                    values['cf_native'] = probabilities
                path = cache_path(directory, group, sample)
                temporary = path.with_suffix('.tmp')
                with temporary.open('wb') as stream:
                    np.savez(stream, **values)
                temporary.replace(path)
                timing['io_seconds'] += perf_counter() - tick
                timing['pairs'] += 1
                write_json(directory / 'progress.json', {'status': 'running', 'stage': 'frozen inference',
                           'processed_pairs': timing['pairs'], 'total_pairs': total,
                           'seconds': previous_seconds + perf_counter() - started})
                print(f'Cache {timing["pairs"]}/{total}: {group}/{sample.sample_id}', flush=True)
    del detector, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    timing['seconds'] = previous_seconds + perf_counter() - started
    timing['seconds_per_pair'] = timing['seconds'] / timing['pairs']
    return timing


class CachedPairs(Dataset):
    def __init__(self, directory, group, samples):
        self.paths = [cache_path(directory, group, sample) for sample in samples]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with np.load(self.paths[index], allow_pickle=False) as saved:
            return (torch.from_numpy(saved['features'].astype(np.float32)),
                    torch.from_numpy(saved['target'].astype(np.float32)),
                    torch.from_numpy(saved['binary'].astype(bool)))


@torch.inference_mode()
def selection_score(model, loader, device):
    model.eval()
    tp = fp = fn = 0
    for features, target, binary in loader:
        predicted = (model(features.to(device)).sigmoid() >= .5).any(1).cpu()
        tp += int((predicted & binary).sum())
        fp += int((predicted & ~binary).sum())
        fn += int((~predicted & binary).sum())
    return 2 * tp / max(1, 2 * tp + fp + fn)


def train(directory, groups, args, device):
    model = ResidualFusionNet().to(device)
    training = CachedPairs(directory, 'train', groups['train'])
    loader = DataLoader(training, batch_size=args.batch_size, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(args.seed))
    calibration = DataLoader(CachedPairs(directory, 'calibration', groups['calibration']),
                             batch_size=args.batch_size, shuffle=False, num_workers=0)
    positive = sum(training[i][1].sum((1, 2)) for i in range(len(training)))
    negative = len(training) * args.size ** 2 - positive
    positive_weight = (negative / positive.clamp_min(1)).sqrt().clamp(1, 10).to(device)[:, None, None]
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    rows, epoch_times, calibration_times = [], [], []
    best = -1
    initial_score = selection_score(model, calibration, device)
    for epoch in range(1, args.epochs + 1):
        model.train()
        sync(device)
        started = perf_counter()
        losses = []
        for features, target, binary in loader:
            features, target = features.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = fusion_loss(model(features), target, positive_weight)
            if not torch.isfinite(loss):
                raise ValueError('Fusion loss became nonfinite')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(float(loss.detach()))
        sync(device)
        epoch_times.append(perf_counter() - started)
        started = perf_counter()
        score = selection_score(model, calibration, device)
        calibration_times.append(perf_counter() - started)
        row = {'epoch': epoch, 'train_loss': float(np.mean(losses)), 'calibration_f1_256': score,
               'training_seconds': epoch_times[-1], 'calibration_seconds': calibration_times[-1]}
        rows.append(row)
        if score > best:
            best = score
            torch.save({'state_dict': model.state_dict(), 'model_version': MODEL_VERSION,
                        'channels': CHANNELS, 'size': args.size, 'best_epoch': epoch,
                        'seed': args.seed}, directory / 'best.pth')
        with (directory / 'history.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        write_json(directory / 'progress.json', {'status': 'running', 'stage': 'fusion training', 'epoch': epoch,
                   'total_epochs': args.epochs, 'best_calibration_f1': best})
        print(f'Epoch {epoch}/{args.epochs}: loss {row["train_loss"]:.4f}, calibration F1 {score:.2%}, {epoch_times[-1]:.1f}s training', flush=True)
    saved = torch.load(directory / 'best.pth', map_location=device, weights_only=True)
    model.load_state_dict(saved['state_dict'])
    return model.eval(), {'initial_calibration_f1': initial_score, 'best_epoch': saved['best_epoch'],
                         'parameters': sum(p.numel() for p in model.parameters()),
                         'epoch_training_seconds': epoch_times, 'epoch_calibration_seconds': calibration_times,
                         'positive_weight': positive_weight.flatten().cpu().tolist()}


@torch.inference_mode()
def native_scores(model, directory, group, sample, device):
    with np.load(cache_path(directory, group, sample), allow_pickle=False) as saved:
        features = torch.from_numpy(saved['features'].astype(np.float32))[None].to(device)
        original = saved['cf_native'].astype(np.float32)
    shape = original.shape[-2:]
    fusion = F.interpolate(model(features), size=shape, mode='bilinear', align_corners=False).sigmoid()[0].cpu().numpy()
    matched = F.interpolate(torch.logit(features[:, 6:8].clamp(1e-4, 1 - 1e-4)), size=shape,
                            mode='bilinear', align_corners=False).sigmoid()[0].cpu().numpy()
    return {'changeformer': original, 'changeformer_matched_grid': matched, 'fusion': fusion}


def add_histogram(histogram, scores, references):
    for i in range(2):
        bins = np.searchsorted(THRESHOLDS, scores[i].ravel(), side='right')
        truth = references[i].ravel()
        for label, selection in enumerate((~truth, truth)):
            histogram[i, label] += np.bincount(bins[selection], minlength=len(THRESHOLDS) + 1)


def choose_thresholds(histogram):
    output = []
    for direction in histogram:
        false, true = (np.cumsum(row[::-1])[::-1][1:] for row in direction)
        missed = direction[1].sum() - true
        f1 = 2 * true / np.maximum(1, 2 * true + false + missed)
        index = max(range(len(THRESHOLDS)), key=lambda i: (f1[i], -abs(float(THRESHOLDS[i]) - .5)))
        output.append(float(THRESHOLDS[index]))
    return output


def evaluate(model, directory, groups, device):
    started = perf_counter()
    histograms = {name: np.zeros((2, 2, len(THRESHOLDS) + 1), np.int64)
                  for name in ['changeformer', 'changeformer_matched_grid', 'fusion']}
    for sample in groups['calibration']:
        labels = np.stack((read_mask(sample.new, 'label1'), read_mask(sample.demolished, 'label2')))
        for name, scores in native_scores(model, directory, 'calibration', sample, device).items():
            add_histogram(histograms[name], scores, labels)
    thresholds = {name: choose_thresholds(histogram) for name, histogram in histograms.items()}
    calibration_seconds = perf_counter() - started
    started = perf_counter()
    meters = {name: ChangeMetrics(True) for name in ['changeformer_0.50', 'changeformer_tuned',
              'changeformer_matched_grid_tuned', 'fusion_0.50', 'fusion_tuned']}
    per_pair = []
    for sample in groups['evaluation']:
        scores = native_scores(model, directory, 'evaluation', sample, device)
        labels = np.stack((read_mask(sample.new, 'label1'), read_mask(sample.demolished, 'label2')))
        binary = read_mask(sample.binary)
        predictions = {'changeformer_0.50': scores['changeformer'] > .5,
                       'fusion_0.50': scores['fusion'] >= .5}
        for name in histograms:
            predictions[name + '_tuned'] = scores[name] >= np.asarray(thresholds[name])[:, None, None]
        row = {'sample_id': sample.sample_id}
        for name, prediction in predictions.items():
            meters[name].update(prediction.any(0), binary, prediction, labels)
            local = ChangeMetrics(True)
            local.update(prediction.any(0), binary, prediction, labels)
            row[name] = local.compute()
        per_pair.append(row)
    write_json(directory / 'per-pair.json', per_pair)
    return {name: meter.compute() for name, meter in meters.items()}, thresholds, {
        'native_threshold_calibration_seconds': calibration_seconds,
        'heldout_evaluation_seconds': perf_counter() - started}


def estimates(args, cache, training, evaluation, groups):
    per_train = float(np.median(training['epoch_training_seconds'])) / args.train_pairs
    per_cal = float(np.median(training['epoch_calibration_seconds'])) / args.calibration_pairs
    native_per_cal = evaluation['native_threshold_calibration_seconds'] / args.calibration_pairs
    native_per_eval = evaluation['heldout_evaluation_seconds'] / args.evaluation_pairs
    plans = {}
    for epochs in (args.epochs, 20):
        frozen = cache['seconds_per_pair'] * (SPLIT_COUNTS['train'] + SPLIT_COUNTS['val'])
        learning = per_train * SPLIT_COUNTS['train'] * epochs
        selection = per_cal * 250 * epochs
        scoring = native_per_cal * 250 + native_per_eval * 250
        nominal = frozen + learning + selection + scoring
        plans[str(epochs) + '_epochs'] = {'cache_seconds': frozen, 'training_seconds': learning,
                    'epoch_selection_seconds': selection, 'native_scoring_seconds': scoring,
                    'total_seconds': nominal, 'planning_range_seconds': [nominal * .8, nominal * 1.5],
                    'training_pairs': 3500, 'calibration_pairs': 250, 'fusion_heldout_val_pairs': 250}
    plans['optional_final_1000_test_pairs_seconds'] = (cache['seconds_per_pair'] + native_per_eval) * 1000
    return {'method': 'Linear extrapolation from measured pilot stage times; GPU clocks, I/O and dataset composition can vary',
            'base_models_retrained': False, 'plans': plans}


def write_report(directory, result, config):
    lines = ['# Frozen-model residual fusion', '',
             f"Trained only a {result['training']['parameters']:,}-parameter residual encoder/decoder for {config['epochs']} epochs "
             f"on {len(config['sample_ids']['train'])} training pairs. Used {len(config['sample_ids']['calibration'])} validation "
             f"pairs for checkpoint/threshold selection and {len(config['sample_ids']['evaluation'])} separate validation pairs for scoring.", '',
             'ChangeFormer and RF-DETR remained frozen. Inputs: both RGB dates, directional ChangeFormer probabilities, '
             'and max confidence-weighted RF-DETR mask probability for each date. Confidence maps retain all queries.', '',
             'Evaluation uses native image grids. Thresholds are selected separately for each direction using calibration labels only. '
             'The held-out subset is held out from fusion tuning; the existing ChangeFormer checkpoints were previously selected on full validation. '
             'The test split was unused.', '',
             '| Method | Precision | Recall | Binary F1 | IoU | Construction F1 | Demolition F1 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name, m in result['methods'].items():
        lines.append(f"| {name} | {m['precision']:.2%} | {m['recall']:.2%} | {m['changed_f1']:.2%} | {m['iou']:.2%} | {m['new_construction_f1']:.2%} | {m['demolition_f1']:.2%} |")
    lines.extend(['', '## Timings and extrapolation', '',
                  f"Run wall time: {result['seconds']:.1f} seconds. Frozen-output cache: {result['cache_timing']['seconds']:.1f} seconds "
                  f"for {result['cache_timing']['pairs']} pairs. Actual devices: {config['actual_devices']}.", '',
                  '| Full-run plan | Frozen cache | Fusion training | Selection and scoring | Total | Planning range |',
                  '| --- | ---: | ---: | ---: | ---: | ---: |'])
    for name, timing in result['runtime_estimate']['plans'].items():
        if not isinstance(timing, dict):
            continue
        low, high = timing['planning_range_seconds']
        lines.append(f"| 3,500 train + 500 val, {name} | {timing['cache_seconds']/60:.1f} min | {timing['training_seconds']/60:.1f} min | "
                     f"{(timing['epoch_selection_seconds']+timing['native_scoring_seconds'])/60:.1f} min | {timing['total_seconds']/60:.1f} min | {low/60:.0f}–{high/60:.0f} min |")
    lines.extend(['', result['runtime_estimate']['method'], '',
                  'Existing binary footprint caches cannot replace these continuous evidence caches. Full-run estimates include fresh frozen inference. '
                  'When reusing fusion caches, subtract the frozen-cache stage. Estimates assume the same input sizes, batch size and device.'])
    (directory / 'report.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='auto')
    parser.add_argument('--train-pairs', type=int, default=128)
    parser.add_argument('--calibration-pairs', type=int, default=20)
    parser.add_argument('--evaluation-pairs', type=int, default=20)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--seed', type=int, default=50)
    cache_options = parser.add_mutually_exclusive_group()
    cache_options.add_argument('--from-cache', type=Path, help='Train a new fusion run using an existing compatible fusion cache')
    cache_options.add_argument('--resume', type=Path, help='Continue caching and train with the original settings in an unfinished run')
    args = parser.parse_args()
    cached_config = None
    source = args.resume or args.from_cache
    if source:
        cached_config = json.loads((source / 'config.json').read_text())
        inherited = ('train_pairs', 'calibration_pairs', 'evaluation_pairs', 'size', 'seed')
        if args.resume:
            inherited += ('epochs', 'batch_size', 'learning_rate', 'device')
        for key in inherited:
            setattr(args, key, cached_config[key])
        args.dataset = Path(cached_config['dataset'])
    if min(args.epochs, args.batch_size) < 1 or args.size < 32 or args.size % 4 or args.learning_rate <= 0:
        parser.error('Use positive epochs, batch size and learning rate; size must be divisible by four and at least 32')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; use your GPU terminal or --device cpu')
    args.device = str(device)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    groups = select(args.dataset, args.train_pairs, args.calibration_pairs, args.evaluation_pairs, args.seed)
    manifest = json.loads((ROOT / 'Code/reviewer_models.json').read_text())
    adapter = ChangeFormerMasks(ROOT / 'Runs', args.dataset, args.device, selection=manifest['changeformer'])
    full_split = (args.train_pairs == SPLIT_COUNTS['train']
                  and args.calibration_pairs + args.evaluation_pairs == SPLIT_COUNTS['val'])
    run_type = 'train-val' if full_split else 'pilot-val'
    directory = args.resume.resolve() if args.resume else create_run('residual-fusion', run_type)
    if args.from_cache:
        args.from_cache = args.from_cache.resolve()
    with (directory / '.fusion.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'Fusion is already running in {directory}')
        run(directory, groups, args, device, adapter, cached_config)


def run(directory, groups, args, device, adapter, cached_config):
    config = {**{key: value for key, value in vars(args).items() if key not in ('from_cache', 'resume')},
              'cache_source': str(args.from_cache) if args.from_cache else None,
              'dataset': str(args.dataset.resolve()), 'model_version': MODEL_VERSION,
              'split': 'val', 'channels': CHANNELS, 'base_models_frozen': True,
              'sample_ids': {name: [s.sample_id for s in samples] for name, samples in groups.items()},
              'changeformer': adapter.checkpoints,
              'rfdetr_sha256': {name: checkpoint_digest(BUILDINGS / name)
                                for name in ('config.json', 'preprocessor_config.json', 'model.safetensors')},
              'cache': 'RGB normalized [-1,1]; continuous probabilities/confidences stored float16; training labels nearest-neighbor',
              'checkpoint_selection': 'best calibration union F1 at fusion grid, fixed 0.50 cutoff',
              'threshold_selection': 'native-grid calibration directional F1, thresholds 0.05 through 0.95',
              'test_split_used': False, 'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None}
    previous_seconds = 0.
    if cached_config:
        for key in ('sample_ids', 'changeformer', 'rfdetr_sha256', 'channels', 'model_version'):
            if json.loads(json.dumps(config[key])) != cached_config[key]:
                raise ValueError(f'Incompatible fusion cache: {key}')
    if args.resume:
        summary = json.loads((directory / 'summary.json').read_text())
        if summary['status'] == 'completed' or cached_config.get('cache_source'):
            raise ValueError('Resume requires an unfinished run with its own fusion cache')
        timing_path = directory / 'cache-timing.json'
        progress_path = directory / 'progress.json'
        if timing_path.is_file():
            previous_seconds = json.loads(timing_path.read_text())['seconds']
        elif progress_path.is_file():
            progress = json.loads(progress_path.read_text())
            previous_seconds = progress['seconds'] if progress.get('stage') == 'frozen inference' else 0.
        config = cached_config
    if args.from_cache:
        for group, samples in groups.items():
            for sample in samples:
                if not cache_path(args.from_cache, group, sample).is_file():
                    raise ValueError('Fusion cache is incomplete; finish fresh caching first')
        (directory / 'cache').symlink_to(args.from_cache / 'cache', target_is_directory=True)
        config['actual_devices'] = {**cached_config['actual_devices'], 'fusion': str(device)}
    write_json(directory / 'config.json', config)
    write_json(directory / 'summary.json', {'status': 'running', 'stage': 'frozen evidence caching'})
    print(f'Run: {directory}', flush=True)
    started = perf_counter()
    try:
        if args.from_cache:
            timing_path = args.from_cache / 'cache-timing.json'
            cache = (json.loads(timing_path.read_text()) if timing_path.is_file() else
                     dict(json.loads((args.from_cache / 'summary.json').read_text())['cache_timing']))
            cache.update(reused=True, source_seconds=cache['seconds'], seconds=0.)
        else:
            cache = prepare(directory, groups, args, adapter, config, previous_seconds)
        write_json(directory / 'cache-timing.json', cache)
        model, training = train(directory, groups, args, device)
        methods, thresholds, evaluation = evaluate(model, directory, groups, device)
        saved = torch.load(directory / 'best.pth', map_location='cpu', weights_only=True)
        saved.update(thresholds=thresholds['fusion'], base_checkpoints=adapter.checkpoints,
                     rfdetr_sha256=config['rfdetr_sha256'])
        torch.save(saved, directory / 'best.pth')
        result = {'status': 'completed', 'checkpoint_source': 'Frozen ChangeFormer and RF-DETR; locally trained residual fusion',
                  'metrics': methods['fusion_tuned'], 'methods': methods, 'thresholds': thresholds,
                  'cache_timing': cache, 'training': training, 'evaluation_timing': evaluation,
                  'runtime_estimate': estimates(args, cache, training, evaluation, groups),
                  'seconds': perf_counter() - started}
        write_report(directory, result, config)
        write_json(directory / 'summary.json', result)
        write_json(directory / 'progress.json', {'status': 'completed', 'seconds': result['seconds']})
        print(f"Completed: {directory / 'report.md'}", flush=True)
    except BaseException as error:
        write_json(directory / 'summary.json', {'status': 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                                               'error': str(error), 'seconds': perf_counter() - started})
        raise


if __name__ == '__main__':
    main()
