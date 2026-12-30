"""Sample 10,000 train utterances each from GigaSpeech-S (shards 0..50) and WenetSpeech-S (shards 0..22),
strictly disjoint from val/test shards, reusing existing WAVs under ASR_prompt_only_code/audio.
"""
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

sys.path.insert(0, '/path/to/workspace/ASR_prompt_only_code')
from model import normalize_asr, write_json

SEED = 20261126
DATASETS = {
    'gigaspeech': {'dir': '/path/to/workspace/ASR_datasets/GigaSpeech-S/data', 'train_shards': (0, 50)},
    'wenetspeech': {'dir': '/path/to/workspace/ASR_datasets/WenetSpeech-S/data', 'train_shards': (0, 22)},
}
EXP_DIR = Path('/path/to/workspace/audio_calibration_final/asr_exp_20k')
AUDIO_ROOT = Path('/path/to/workspace/ASR_prompt_only_code/audio')


def stable_rank(uid: str) -> str:
    return hashlib.sha256(f'{SEED}:{uid}'.encode('utf-8')).hexdigest()


def sample_train(task: str, shard_paths: list[Path], target_n: int) -> list[dict]:
    t0 = time.monotonic()
    audio_dir = AUDIO_ROOT / task
    audio_dir.mkdir(parents=True, exist_ok=True)
    per_shard_quota = max(1, (target_n + len(shard_paths) - 1) // len(shard_paths))
    selected = []
    seen_ids = set()

    for si, shard in enumerate(shard_paths, 1):
        if len(selected) >= target_n:
            break
        pf = pq.ParquetFile(shard)
        meta = pf.read(columns=['id', 'text', 'duration'])
        cands = []
        for idx, (uid, txt, dur) in enumerate(zip(meta['id'].to_pylist(), meta['text'].to_pylist(), meta['duration'].to_pylist())):
            if uid in seen_ids or dur is None or not (1.0 <= float(dur) <= 20.0):
                continue
            if not normalize_asr(txt, task):
                continue
            cands.append((stable_rank(uid), idx, uid))
        cands.sort()
        need = min(per_shard_quota, target_n - len(selected), len(cands))
        chosen = {idx for _, idx, _ in cands[:need]}
        if not chosen:
            continue

        row_offset = 0
        for batch in pf.iter_batches(batch_size=64):
            blen = batch.num_rows
            if any(row_offset <= ci < row_offset + blen for ci in chosen):
                for li, row in enumerate(batch.to_pylist()):
                    gi = row_offset + li
                    if gi not in chosen:
                        continue
                    uid = str(row['id'])
                    seen_ids.add(uid)
                    wav_path = audio_dir / f'{stable_rank(uid)[:24]}.wav'
                    if not wav_path.exists():
                        wav, sr = sf.read(io.BytesIO(row['audio']['bytes']))
                        sf.write(wav_path, wav, sr)
                    selected.append({
                        'id': f'{task}-{uid}',
                        'raw_id': uid,
                        'task': task,
                        'audio': str(wav_path),
                        'text': str(row['text']).strip(),
                        'duration': round(float(row['duration']), 3),
                        'shard': shard.name,
                    })
            row_offset += blen
        if si % 10 == 0 or si == len(shard_paths):
            print(f'[{task}] shard {si}/{len(shard_paths)}, collected {len(selected)}/{target_n} ({time.monotonic()-t0:.1f}s)', flush=True)

    assert len(selected) == target_n, f'{task}: got {len(selected)} != {target_n}'
    return selected


def main():
    summary = {}
    for task, cfg in DATASETS.items():
        all_shards = sorted(Path(cfg['dir']).glob('train-*.parquet'))
        s, e = cfg['train_shards']
        rows = sample_train(task, all_shards[s:e], 10000)
        out_p = EXP_DIR / 'data' / f'{task}.train.json'
        out_p.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
        summary[task] = {'n': len(rows), 'total_hours': round(sum(r['duration'] for r in rows) / 3600.0, 2)}
    write_json(EXP_DIR / 'data' / 'summary.json', summary)
    print('PREPARE_20K_DONE', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
