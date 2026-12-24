"""Inspect failed validators on the original fictional case, without opening PANDORA."""
import json
import tempfile
from pathlib import Path

import experiment
from common import read
from gpu import GPU

SAMPLE = [
    'I plan my week in a notebook every Sunday.',
    'During holidays I sometimes abandon my schedule and improvise.',
    'I took my neighbor shopping when she broke her leg.',
    'I enjoy trying unfamiliar recipes and hosting large dinners.',
]

original = experiment.Session.__call__


def inspect_call(self, stage, scope, data, validator, extra):
    def inspect_validator(value):
        try:
            return validator(value)
        except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
            expected = None
            if stage == 'Q':
                expected = {'item_ids': [i for i, _ in data['items']]}
            elif stage == 'P':
                expected = {'evidence_ids': list(data['evidence']),
                            'metadata_fields': [k for k in data if k != 'evidence']}
            print('A1_DIAG_VALIDATION', json.dumps({
                'stage': stage, 'scope': scope, 'error': str(exc),
                'expected': expected, 'returned': value,
            }, ensure_ascii=False), flush=True)
            raise
    return original(self, stage, scope, data, inspect_validator, extra)


if __name__ == '__main__':
    experiment.Session.__call__ = inspect_call
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        backend = GPU()
        def traced_backend(messages, limit):
            try:
                return backend(messages, limit)
            except (RuntimeError, ValueError) as exc:
                print('A1_DIAG_RUNTIME', json.dumps({'limit':limit, 'type':type(exc).__name__,
                      'message':str(exc)}, ensure_ascii=False), flush=True)
                raise
        _, summary = experiment.execute({'fiction': SAMPLE}, out, traced_backend, 'v1', 'diagnostic', 'train')
        for path in sorted((out / 'calls').glob('*.json')):
            event = read(path)
            if not event['valid']:
                print('A1_DIAG_EVENT', json.dumps({k: event.get(k) for k in (
                    'stage', 'scope', 'attempt', 'json_valid', 'at_limit',
                    'input_tokens', 'output_tokens', 'error', 'raw',
                )}, ensure_ascii=False), flush=True)
        print('A1_DIAG_COVERAGE', json.dumps({k: v['coverage'] for k, v in summary['conditions'].items()}))
        print('A1_DIAG_SUMMARY', json.dumps({k: summary[k] for k in ('quote_rate','neutral_corrected_items','accepted_questionnaire_items','neutral_corrected_calls','peak_vram','mean_s','errors')}))
