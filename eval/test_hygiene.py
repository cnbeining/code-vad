"""Synthetic-only regression checks for threshold transfer and weighted AUC."""
import json
import sys
import tempfile
import wave
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'eval'), str(ROOT / 'eval/m2')]
import test_eval as fixture
import eval_vad as ev
from extval import wauc


def test_auc():
    cases = [
        ([1, 1, 1, 1], [1, 0, 1, 0], [1, 1, 1, 1]),
        ([0, 1, 1, 2, 2], [0, 0, 1, 0, 1], [1, 1, 1, 1, 1]),
        ([4, 3, 2, 1], [0, 0, 1, 1], [1, 1, 1, 1]),
        ([1, 1, 2, 3, 3], [1, 0, 1, 0, 1], [2, 5, 3, 7, 11]),
    ]
    for scores, labels, weights in cases:
        s, y, w = np.array(scores), np.array(labels, dtype=bool), np.array(weights)
        pair = sum(w[i] * w[j] * ((s[i] > s[j]) + .5 * (s[i] == s[j]))
                   for i in range(len(s)) for j in range(len(s)) if y[i] and not y[j])
        expected = pair / w[y].sum() / w[~y].sum()
        assert np.isclose(wauc(s, y, w), expected)
        assert np.isclose(wauc(s[::-1], y[::-1], w[::-1]), expected)
    print('PASS weighted AUC: tied, partial, reversed and weighted pairwise comparisons')


def test_transfer(tmp):
    bench = tmp / 'bench'
    fixture.build(bench)
    for split in ('dev', 'holdout'):
        manifest = bench / f'manifest_{split}.jsonl'
        records = [json.loads(line) for line in manifest.read_text().splitlines()]
        records[0]['category'] = 'real_world'
        if split == 'holdout':
            for record in records:
                path = bench / record['wav_path']
                with wave.open(str(path), 'rb') as wav:
                    params = wav.getparams()
                    samples = np.frombuffer(wav.readframes(params.nframes), dtype='<i2')
                with wave.open(str(path), 'wb') as wav:
                    wav.setparams(params)
                    wav.writeframes((samples * 0.4).astype('<i2').tobytes())
                record['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest.write_text(''.join(json.dumps(r) + '\n' for r in records))
    digest = fixture.resum(bench)
    ev.PIN_FILE = tmp / 'pin'
    ev.DEFAULT_BENCH = str(tmp / 'not-bench')
    common = ['--detectors', 'code_vad', '--expected-sha256sums-digest', digest]
    dev, target, transferred = (tmp / x for x in ('dev.json', 'target.json', 'transferred.json'))
    def run(*args):
        rc, text = fixture.run(bench, *common, *args)
        assert rc == 0, text
        return text
    run('--out-json', str(dev))
    before = run('--split', 'holdout', '--allow-locked-holdout', '--out-json', str(target))
    after = run('--split', 'holdout', '--allow-locked-holdout', '--out-json', str(transferred),
                '--thresholds-from', str(dev))
    assert '## Real-world summary' in before and '## Dev-transferred thresholds' in after
    a, b, d = [json.loads(p.read_text()) for p in (target, transferred, dev)]
    original, changed = a['detectors']['code_vad'], b['detectors']['code_vad']
    assert any(original['global'][f'global_tau{p}']['tau'] !=
               d['detectors']['code_vad']['global'][f'global_tau{p}']['tau'] for p in (1, 5))
    t = changed.pop('transferred')
    # Runtime measurements vary; all other existing result fields remain unchanged.
    original.pop('rtf'); changed.pop('rtf')
    assert original == changed
    assert 'real_world' in t['slices'] and 'babble' in t['slices']
    sums, _ = ev.verify_bench(bench, 'manifest_holdout.jsonl', {'fixture': digest}, False)
    records = ev.load_manifest(bench, sums, 'holdout')
    det = ev.dets.REGISTRY['code_vad'][1]()
    clips = []
    for rec in records:
        x = ev.load_wav(ev.read_verified(bench, sums, rec['wav_path']), rec)
        n = len(x) // ev.HOP
        score, _, _ = ev.score_clip(det, x)
        y = ev.overlap_us(rec['speech_us'], n) >= ev.HOP_US // 2
        keep = ev.overlap_us(rec['ignore_us'], n) == 0
        clips.append((score[keep], y[keep]))
    groups = {'global': [i for i, r in enumerate(records) if ev.in_headline(r)],
              **ev.slices_of(records)}
    for name, indices in groups.items():
        scores = np.concatenate([clips[i][0] for i in indices])
        labels = np.concatenate([clips[i][1] for i in indices])
        actual = t['global'] if name == 'global' else t['slices'][name]
        for p in (1, 5):
            tau = d['detectors']['code_vad']['global'][f'global_tau{p}']['tau']
            assert actual[f'tau{p}']['tau'] == tau
            for field, mask, pred in [('miss', labels, scores < tau),
                                      ('fa', ~labels, scores >= tau)]:
                expected = float(pred[mask].mean()) if mask.any() else None
                assert actual[f'tau{p}'][field] == expected, (name, p, field)
    print('PASS synthetic two-split CLI: transferred global and all slices match manual rates; default metrics preserved')


if __name__ == '__main__':
    test_auc()
    with tempfile.TemporaryDirectory(prefix='eval-hygiene-') as directory:
        test_transfer(Path(directory))
