from pathlib import Path

import pytest
import yaml

from model_quality.gates.quality_gate import evaluate_gate


def test_quality_gate_pass(passing):
    assert evaluate_gate(passing)['status'] == 'PASS'


@pytest.mark.parametrize('value', [float('nan'), float('inf'), 1.01, -1, True, '0.8', None])
def test_invalid_scores_and_thresholds_block(passing, tmp_path, value):
    th = yaml.safe_load(Path('configs/launch_gate.yaml').read_text())
    th['model_quality']['macro_f1_min'] = value
    p = tmp_path / 'gate.yaml'
    p.write_text(yaml.safe_dump(th))
    assert evaluate_gate(passing, p)['status'] == 'BLOCK'
    passing['model_quality']['best_macro_f1'] = value
    assert evaluate_gate(passing)['status'] == 'BLOCK'


def test_gate_requires_complete_known_configuration(passing, tmp_path):
    p = tmp_path / 'gate.yaml'
    th = yaml.safe_load(Path('configs/launch_gate.yaml').read_text())
    for config in ({}, {'model_quality': {'macro_f1_minx': .5}}, {**th, 'typo': {'extra': 1}},
                   {**th, 'drift': {'max_psi': .25}}):
        p.write_text(yaml.safe_dump(config))
        assert evaluate_gate(passing, p)['status'] == 'BLOCK'
    passing['model_quality']['evaluated_rows'] = 0
    assert evaluate_gate(passing)['status'] == 'BLOCK'
