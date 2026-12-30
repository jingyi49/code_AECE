import csv
import json
from pathlib import Path

QS_ROOT = Path('/path/to/scratch/QualiSpeech')
OUT_DIR = Path('/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp/qs_full_exp')

ASPECTS = [
    (
        'Speed', 'speed', 'Speed',
        'How would you assess the speaking speed in the audio?',
        ['5. Very fast', '4. Mostly fast', '3. Moderate speed', '2. Fairly slow', '1. Very slow'],
    ),
    (
        'Naturalness', 'naturalness', 'Naturalness',
        'How would you rate the naturalness of the audio?',
        ['5. Very natural', '4. Mostly natural', '3. Somewhat natural', '2. Fairly unnatural', '1. Very unnatural'],
    ),
    (
        'Background noise', 'noise', 'Noise',
        'How would you rate the noise level in the audio?',
        ['5. Not noticeable', '4. Slightly noticeable', '3. Noticeable but not intrusive', '2. Somewhat intrusive', '1. Very intrusive'],
    ),
    (
        'Distortion', 'distortion', 'Distortion',
        'How would you rate the level of distortion in the audio?',
        ['5. Not distorted', '4. Slightly distorted', '3. Somewhat distorted', '2. Fairly distorted', '1. Very distorted'],
    ),
    (
        'Listening effort', 'listening_effort', 'Listening effort',
        'How would you rate the intelligibility of the audio you just listened to?',
        [
            '5. Complete relaxation possible; no effort required',
            '4. Attention necessary; no appreciable effort required',
            '3. Moderate effort required',
            '2. Considerable effort required',
            '1. No meaning understood with any feasible effort',
        ],
    ),
    (
        'Continuity', 'continuity', 'Continuity',
        'How would you rate the continuity of the audio?',
        ['5. Very smooth', '4. Mostly smooth', '3. Somewhat smooth', '2. Fairly disjointed', '1. Very disjointed'],
    ),
    (
        'Overall quality', 'overall', 'Overall',
        'How would you rate the overall quality of the audio?',
        ['5. excellent', '4. good', '3. fair', '2. poor', '1. bad'],
    ),
]

def build_split(split: str):
    csv_path = QS_ROOT / f'{split}.csv'
    wav_dir = QS_ROOT / 'wav' / split
    rows = []
    missing_wav = 0
    bad_score = 0
    with csv_path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        for r in reader:
            wav_name = r['id'].strip()
            wav_path = wav_dir / wav_name
            if not wav_path.exists():
                missing_wav += 1
                continue
            for col, slug, cat, question, choices in ASPECTS:
                raw_score = r[col].strip()
                try:
                    score = int(round(float(raw_score)))
                except Exception:
                    bad_score += 1
                    continue
                if score < 1 or score > 5:
                    bad_score += 1
                    continue
                gold_idx = 5 - score
                rows.append({
                    'id': f'qs_{split}_{slug}_{wav_name}',
                    'task': 'qualispeech',
                    'category': cat,
                    'task_name': cat,
                    'split': split,
                    'source_group': f'QualiSpeech:{split}:{wav_name}',
                    'question': question,
                    'choices': choices,
                    'answer': choices[gold_idx],
                    'gold_index': gold_idx,
                    'gold_indices': [gold_idx],
                    'audio_ref': {'kind': 'file', 'path': str(wav_path)},
                })
    out_path = OUT_DIR / f'qs_{split}_{len(rows)}.manifest.jsonl'
    with out_path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f'{split}: rows={len(rows)} missing_wav={missing_wav} bad_score={bad_score} -> {out_path}')

if __name__ == '__main__':
    build_split('train')
    build_split('val')
