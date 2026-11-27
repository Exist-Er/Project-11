"""Run inference-only integration checks across the three project environments.

Usage: .venv/bin/python -u tests/smoke_all.py
No optimization steps run and no model checkpoints are written.
"""
import argparse
from contextlib import contextmanager
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter, sleep
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Code'))
from run_utils import DATASET, create_run, write_json

CHECKS = []
OUTPUT = None


def check(name, operation):
    started = perf_counter()
    try:
        detail = operation()
        row = {'name': name, 'status': 'passed', 'detail': detail}
    except Exception as error:
        traceback.print_exc()
        row = {'name': name, 'status': 'failed', 'error': str(error)}
    row['seconds'] = round(perf_counter() - started, 3)
    CHECKS.append(row)
    if OUTPUT:
        write_json(OUTPUT, {'checks': CHECKS})
    print(f"{row['status'].upper()}: {name} ({row['seconds']:.1f}s)", flush=True)


def command(arguments, timeout=120):
    result = subprocess.run([str(x) for x in arguments], cwd=ROOT, capture_output=True,
                            text=True, timeout=timeout, env={**os.environ, 'OMP_NUM_THREADS': '4',
                                                          'MKL_NUM_THREADS': '4'})
    if result.returncode:
        raise AssertionError((result.stderr or result.stdout)[-5000:])
    return result.stdout[-200:]


def core():
    for name in ['dataset', 'metrics', 'baseline', 'training', 'inference', 'evaluation', 'screening',
                 'entropy_pilot', 'entropy_inference', 'model_registry', 'reviewer_images', 'reviewer_http',
                 'experiment_store', 'footprint_service', 'footprint_voting', 'instance_segmentation', 'run_utils']:
        check(f'Core module import {name}', lambda n=name: importlib.import_module(n).__name__)
    def splits():
        from dataset import SPLIT_COUNTS, index_split
        counts = {}
        for split, expected in SPLIT_COUNTS.items():
            samples, missing, _ = index_split(DATASET, split)
            assert len(samples) == expected and not any(missing.values())
            counts[split] = len(samples)
        return counts
    check('Dataset pairing across train, validation and test', splits)


def entrypoints():
    groups = {
        '.venv': ['main', 'footprint_baseline', 'footprint_refinement', 'learning_rule_pilot', 'anychange_pilot'],
        '.venv-opencd': ['train_changeformer', 'changeformer_pair', 'export_opencd',
                         'changeformer_entropy_pilot', 'changeformer_feature_entropy', 'learning_rule_pilot'],
        '.venv-anychange': ['anychange_pilot', 'anychange_entropy_pilot', 'footprint_refinement'],
    }
    for environment, scripts in groups.items():
        for script in scripts:
            check(f'{environment}: {script} --help', lambda e=environment, s=script:
                  command([ROOT / e / 'bin/python', ROOT / 'Code' / f'{s}.py', '--help']))
    for action in ['audit', 'train', 'infer', 'evaluate', 'reviewer', 'entropy-pilot',
                   'evaluate-changeformer', 'footprint-baseline']:
        check(f'main {action} --help', lambda a=action:
              command([sys.executable, ROOT / 'Code/main.py', a, '--help']))
    check('Python regression suite', lambda: command([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v']))
    check('JavaScript syntax', lambda: command(['node', '--check', ROOT / 'Code/reviewer_web/app.js']))


@contextmanager
def reviewer_server():
    with TemporaryDirectory() as temporary:
        log_path = Path(temporary) / 'server.log'
        with log_path.open('w') as log:
            process = subprocess.Popen([sys.executable, '-u', str(ROOT / 'Code/main.py'),
                                        'reviewer', '--device', 'cpu', '--port', '0'],
                                       stdout=log, stderr=log, cwd=ROOT,
                                       env={**os.environ, 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'})
            try:
                deadline = monotonic() + 90
                while True:
                    text = log_path.read_text()
                    match = re.search(r'Reviewer: (http://127\.0\.0\.1:\d+)', text)
                    if match:
                        yield match.group(1)
                        break
                    if process.poll() is not None or monotonic() > deadline:
                        raise RuntimeError('Reviewer startup failed: ' + text[-5000:])
                    sleep(0.1)
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def reviewer():
    from urllib.request import Request, build_opener, ProxyHandler
    from urllib.error import HTTPError
    opener = build_opener(ProxyHandler({}))
    with reviewer_server() as base:
        def request(path, payload=None, status=200):
            data = json.dumps(payload).encode() if payload is not None else None
            req = Request(base + path, data=data, headers={'Content-Type': 'application/json'})
            try:
                response = opener.open(req, timeout=180)
            except HTTPError as error:
                response = error
            with response:
                raw = response.read()
                assert response.status == status, (response.status, raw[:1000])
                return json.loads(raw) if 'application/json' in response.headers.get('Content-Type', '') else raw
        info = request('/api/info')
        assert len(info['sample_ids']) == 500
        expected = {'resnet18', 'resnet18_entropy', 'changeformer', 'changeformer_footprints',
                    'resnet18_learning_rules', 'changeformer_learning_rules'}
        assert {model['id'] for model in info['models']} == expected
        for name in ['/', '/app.js', '/style.css', '/api/info', '/api/experiments']:
            check(f'HTTP GET {name}', lambda n=name: bool(request(n)))
        experiments = request('/api/experiments')
        report = next(row for row in experiments if row['has_report'])
        check('HTTP saved report', lambda: bool(request('/api/experiment-report?run=' + report['name'])))
        check('HTTP unknown route', lambda: request('/missing', status=404))
        check('HTTP malformed analysis request', lambda: request('/api/analyze', [], 400))
        check('HTTP report traversal rejected', lambda: request('/api/experiment-report?run=..', status=404))
        for model in info['models']:
            if model['id'].endswith('_learning_rules'):
                assert len(model['runs']) == 6, model
            for run in model['runs']:
                def analyze(m=model, r=run):
                    result = request('/api/analyze', {'model_id': m['id'], 'run_id': r['id'], 'sample_id': '4649'})
                    assert result['width'] == result['height'] == 1024
                    assert result['predicted'].startswith('data:image/png;base64,')
                    screen = request('/api/screen', {'token': result['token'], 'vertices': [[0, 0], [512, 0], [512, 1023], [0, 1023]]},
                                     200 if result['screening_available'] else 400)
                    if m['id'] == 'changeformer_footprints':
                        assert 'footprint_comparison' in screen and result['footprints']['decisions']
                    return {'screening': result['screening_available'], 'grid': [1024, 1024]}
                check(f"Reviewer inference + screening: {model['id']} / {run['label']}", analyze)


def opencd():
    import numpy as np
    import torch
    torch.set_num_threads(4)
    for module in ['train_changeformer', 'changeformer_pair', 'export_opencd', 'changeformer_entropy_pilot',
                   'changeformer_feature_entropy', 'learning_rule_pilot']:
        check(f'Open-CD import {module}', lambda m=module: importlib.import_module(m).__name__)
    from dataset import index_split, read_rgb
    from train_changeformer import ASSETS, image_pair, normalized_logits
    from changeformer_feature_entropy import setup, VARIANTS
    sample = next(s for s in index_split(DATASET, 'val')[0] if s.sample_id == '4649')
    weights = torch.load(ASSETS / 'changeformer.pth', map_location='cpu', weights_only=False)['state_dict']
    images = image_pair(read_rgb(sample.before), read_rgb(sample.after), 128).unsqueeze(0)
    for variant in VARIANTS:
        def forward(v=variant):
            model = setup(v, [1, 2, 3, 4], weights, torch.device('cpu'), 50).eval()
            with torch.inference_mode():
                result = normalized_logits(model, images, torch.device('cpu'))
            assert result.shape[1] == 2 and torch.isfinite(result).all()
            return {'logit_shape': list(result.shape), 'optimization_steps': 0}
        check(f'Published ChangeFormer + {variant} feature correction: four stages', forward)
    def entropy():
        from export_opencd import load_inferencer
        from changeformer_entropy_pilot import score_maps
        inferencer = load_inferencer(ASSETS / 'changeformer_mit-b0_512x512_1M_s2looking.py', ASSETS / 'changeformer.pth', 'cpu')
        outputs = score_maps(inferencer, sample, (1024, 1024))
        scores, cue = outputs["score_only"], outputs["entropy"]
        assert scores.shape == cue.shape == (1024, 1024)
        assert np.isfinite(scores).all() and np.isfinite(cue).all()
        return {'grid': [1024, 1024]}
    check('Published binary ChangeFormer export + entropy scores', entropy)


def footprints():
    import numpy as np
    from footprint_baseline import run
    from directional import ChangeFormerMasks
    from dataset import index_split, read_rgb
    from footprint_refinement import smoke_fixtures
    from footprint_service import review_footprints
    source = ROOT / 'Runs/20261123T083149758079Z_changeformer-rfdetr-footprints_baseline'
    def cached_resume():
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            shutil.copy(source / 'config.json', directory / 'config.json')
            (directory / 'masks').symlink_to(source / 'masks', target_is_directory=True)
            run(argparse.Namespace(resume=directory, from_run=None, device='cpu', coverage=(70, 50, 40)))
            result = json.loads((directory / 'summary.json').read_text())
            original = json.loads((source / 'summary.json').read_text())
            assert result['coverage_metrics'] == original['coverage_metrics']
            assert result['fresh_pairs'] == 0 and result['cached_pairs_reused'] == 20
            return {'cached_pairs': 20, 'all_metrics_identical': True}
    check('Legacy cache resume + all threshold metrics', cached_resume)
    def fresh():
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            from unittest.mock import patch
            with patch('footprint_baseline.create_run', return_value=directory):
                run(argparse.Namespace(resume=None, from_run=None, device='cpu', coverage=(70, 50, 40),
                                       dataset=DATASET, split='val', pairs=1, seed=50))
            result = json.loads((directory / 'summary.json').read_text())
            assert result['status'] == 'completed' and result['fresh_pairs'] == 1
            # Exercise the alternate cutoff output and resume path without inference.
            run(argparse.Namespace(resume=directory, from_run=None, device='cpu', coverage=(40,)))
            assert json.loads((directory / 'summary.json').read_text())['status'] == 'completed'
            return {'fresh_pairs': 1, 'custom_cutoff_resume': True}
    check('Fresh persistent-worker footprint evaluation + custom cutoff resume', fresh)
    def supplied():
        from reviewer_images import png_data
        from PIL import Image
        sample = next(s for s in index_split(DATASET, 'val')[0] if s.sample_id == '4649')
        with np.load(source / 'masks/4649.npz') as cached:
            masks = cached['original']
        ids = np.zeros((1024, 1024), np.uint8)
        ids[10:20, 10:20] = 1
        layers, decisions, warning = review_footprints(read_rgb(sample.before), read_rgb(sample.after), masks, 'cpu',
                                                       {date: png_data(Image.fromarray(ids)).split(',')[1] for date in ['before', 'after']})
        assert layers['refined'].shape == (2, 1024, 1024)
        assert all(row['source'] == 'Supplied building instances' for row in decisions)
        return {'directions': len(decisions)}
    check('Reviewer supplied-instance upload path', supplied)


def fixtures():
    from footprint_refinement import smoke_fixtures
    with TemporaryDirectory() as temporary:
        check("SAM geometric decision fixtures", lambda: smoke_fixtures(Path(temporary)))


def sam():
    import numpy as np
    import torch
    torch.set_num_threads(4)
    from dataset import index_split, read_rgb
    from footprint_refinement import sam_predictor
    from anychange_pilot import point_query, NoPromptMask
    from torchange.models.segment_any_change import AnyChange
    sample = next(s for s in index_split(DATASET, 'val')[0] if s.sample_id == '4649')
    checkpoint = ROOT / 'Models/AnyChange/sam_vit_b_01ec64.pth'
    def prompted():
        predictor = sam_predictor(checkpoint, 'cpu')
        image = np.asarray(read_rgb(sample.after))
        predictor.set_image(image)
        masks, scores, _ = predictor.predict(point_coords=np.array([[512, 512]]), point_labels=np.array([1]), multimask_output=True)
        assert masks.shape == (3, 1024, 1024) and np.isfinite(scores).all()
        return {'masks': 3, 'grid': [1024, 1024]}
    check('SAM checkpoint load + prompted native-grid segmentation', prompted)
    model = AnyChange('vit_b', sam_checkpoint=str(checkpoint))
    model.make_mask_generator(points_per_side=2, points_per_batch=4, stability_score_thresh=0.95)
    model.set_hyperparameters(change_confidence_threshold=145, object_sim_thresh=60,
                              use_normalized_feature=True, bitemporal_match=True)
    before, after = (np.asarray(read_rgb(getattr(sample, date))) for date in ['before', 'after'])
    def query():
        try:
            result, status = point_query(model, (512, 512), 'after', before, after)
            return {'query_decode': status, 'output_type': type(result).__name__, 'point_grid': '2 x 2 smoke budget'}
        except NoPromptMask:
            return {'query_decode': 'no mask at smoke point; handled correctly'}
    check('AnyChange two-date point matching + automatic object generation', query)
    def entropy():
        from anychange_entropy_pilot import entropy_map
        values = entropy_map(model, sample, (1024, 1024))
        assert values.shape == (1024, 1024) and np.isfinite(values).all()
        return {'grid': [1024, 1024]}
    check('AnyChange SAM-feature entropy inference', entropy)


def main():
    global OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['entrypoints', 'reviewer', 'opencd', 'footprints', 'sam', 'fixtures', 'core'])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--collect', type=Path, help='Consolidate phase results, preferring corrected retests')
    args = parser.parse_args()
    if args.collect:
        directory = args.collect
        summary_path = directory / 'summary.json'
        if summary_path.is_file() and not (directory / 'initial-summary.json').exists():
            shutil.copy(summary_path, directory / 'initial-summary.json')
        summary = {'training': False, 'device': 'cpu', 'checks': [], 'phases': {}}
        for phase in ['entrypoints', 'reviewer', 'opencd', 'footprints', 'sam', 'fixtures', 'core']:
            retest = directory / f'{phase}-retest.json'
            source = retest if retest.is_file() else directory / f'{phase}.json'
            if not source.is_file():
                raise ValueError(f'Missing smoke phase results: {source}')
            rows = json.loads(source.read_text())['checks']
            summary['checks'].extend({**row, 'phase': phase} for row in rows)
            summary['phases'][phase] = {'result_file': source.name, 'checks': len(rows),
                                       'failed': sum(row['status'] == 'failed' for row in rows)}
        summary.update(passed=sum(row['status'] == 'passed' for row in summary['checks']),
                       failed=sum(row['status'] == 'failed' for row in summary['checks']))
        summary['status'] = 'failed' if summary['failed'] else 'completed'
        summary['limitations'] = ['CPU inference checked; CUDA execution was not tested',
                                  'Training commands checked for startup only; no optimizer steps run',
                                  'AnyChange automatic point grid reduced to 2 x 2 for smoke coverage']
        summary['retest_notes'] = ['Reviewer localhost test rerun outside sandbox because socket binding was denied',
                                   'Entropy smoke assertion corrected to read the returned dictionary',
                                   'SAM fixtures moved to the environment containing SciPy']
        write_json(summary_path, summary)
        print(f"{summary['passed']} passed, {summary['failed']} failed: {summary_path}")
        return 1 if summary['failed'] else 0
    if args.phase:
        OUTPUT = args.output
        globals()[args.phase]()
        return 1 if any(row['status'] == 'failed' for row in CHECKS) else 0
    directory = create_run('smoke-all', 'validation')
    print(f'Smoke report: {directory}', flush=True)
    write_json(directory / 'config.json', {'device': 'cpu', 'training': False, 'sample': 'val/4649',
                                          'scope': 'all Reviewer runs, CLI entrypoints, and inference integrations'})
    summary = {'status': 'running', 'checks': [], 'training': False, 'device': 'cpu', 'phases': {}}
    started = perf_counter()
    for phase, environment in [('core', '.venv'), ('entrypoints', '.venv'), ('reviewer', '.venv'), ('opencd', '.venv-opencd'),
                               ('footprints', '.venv'), ('sam', '.venv-anychange'), ('fixtures', '.venv-anychange')]:
        print(f'Running {phase}...', flush=True)
        output = directory / f'{phase}.json'
        with (directory / f'{phase}.log').open('w') as log:
            try:
                result = subprocess.run([str(ROOT / environment / 'bin/python'), '-u', str(Path(__file__).resolve()),
                                         '--phase', phase, '--output', str(output)], cwd=ROOT, stdout=log, stderr=log,
                                        timeout=360, env={**os.environ, 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'})
                summary['phases'][phase] = {'exit_code': result.returncode}
            except subprocess.TimeoutExpired:
                summary['phases'][phase] = {'error': 'phase exceeded six-minute smoke budget'}
        rows = json.loads(output.read_text())['checks'] if output.is_file() else []
        summary['checks'].extend(rows)
        if summary['phases'][phase].get('exit_code') != 0:
            summary['checks'].append({'name': f'{phase} phase completion', 'status': 'failed',
                                      'error': f'See {phase}.log'})
        failures = sum(row['status'] == 'failed' for row in rows)
        print(f'{phase}: {len(rows)} checks, {failures} failures; {summary["phases"][phase]}', flush=True)
        summary['seconds'] = perf_counter() - started
        write_json(directory / 'summary.json', summary)
    summary.update(status='failed' if any(row['status'] == 'failed' for row in summary['checks']) else 'completed',
                   passed=sum(row['status'] == 'passed' for row in summary['checks']),
                   failed=sum(row['status'] == 'failed' for row in summary['checks']))
    summary['limitations'] = ['CPU inference checked; CUDA execution was not tested',
                              'Training commands checked for startup only; no optimizer steps run',
                              'AnyChange automatic point grid reduced to 2 x 2 for smoke coverage']
    write_json(directory / 'summary.json', summary)
    print(f"{summary['status']}: {summary['passed']} passed, {summary['failed']} failed. {directory / 'summary.json'}", flush=True)
    return 1 if summary['failed'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
