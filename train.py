"""Train the fixed course model and export one Top-5 submission."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True,
                        help='Course directory containing data/ and features/')
    parser.add_argument('--output', type=Path, default=Path('submission.csv'))
    args = parser.parse_args()
    root = args.data_root.resolve()
    output = args.output.resolve()
    if output.suffix.lower() != '.csv' or output.is_relative_to(root / 'data'):
        parser.error('Choose a CSV output outside the course data/ directory.')
    for name in ('data/items.csv', 'data/symptoms.csv', 'data/test.csv',
                 'data/train_interactions.csv', 'data/user_features.csv',
                 'features/herb_bge.npz', 'features/symptom_bge.npz'):
        if not (root / name).is_file():
            parser.error(f'Missing course file: {root / name}')

    import torch
    if not torch.cuda.is_available():
        parser.error('CUDA is required. Check the NVIDIA driver and the PyTorch build.')
    torch.set_num_threads(6)
    import data
    import base_training
    import mixup_data
    import mixup
    import ensemble

    cfg = json.loads((ROOT / 'config.json').read_text(encoding='utf-8'))
    _, labels, test, herbs, symptoms = data.load_data(root / 'data')
    if (len(herbs), len(symptoms)) != (805, 390) or set(labels) != set(range(27012)) \
            or set(test) != set(range(27012, 33765)):
        parser.error('Expected the original Herb Recommendation 2026 course split and IDs.')
    print('[1/6] CatBoost + Graph100', flush=True)
    pools, tree, graph = base_training.run(root)
    print('[2/6] Mixup', flush=True)
    mixed = mixup.fit(*mixup_data.run(root), pools)
    predictions = ensemble.predict((pools, tree, graph, mixed), cfg, root)
    if predictions.keys() != test.keys() or any(
        len(set(row)) != 5 or len(row) != 5 or any(not 0 <= i < len(herbs) for i in row)
        for row in predictions.values()
    ):
        raise ValueError('Invalid Top-5 predictions')
    output.parent.mkdir(parents=True, exist_ok=True)
    data.write_submission(output, predictions)
    print(f'Wrote {len(predictions)} rows to {output}')


if __name__ == '__main__':
    main()
