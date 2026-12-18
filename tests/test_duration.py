import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from satb_singer.synthesizer import _load_duration_model, build_sequence


def note(py, start, end, midi=60):
    return dict(pinyin=py, start_sec=start, end_sec=end, midi=midi,
                is_slur=py == '-', dur_beat=1)


class DurationTests(unittest.TestCase):
    def setUp(self):
        self.lexicon = {'a': ['zh/a'], 'qing': ['zh/q', 'zh/ing'],
                        'tian': ['zh/t', 'zh/ian'], 'di': ['zh/d', 'zh/i']}
        self.types = {'zh/a': 'vowel', 'zh/q': 'fricative', 'zh/t': 'stop', 'zh/d': 'stop'}
        self.mapping = {p: i for i, p in enumerate(
            'SP zh/a zh/q zh/ing zh/t zh/ian zh/d zh/i zh/ie zh/n'.split())}
        self.frame = 512 / 44100

    def sequence(self, notes, **kwargs):
        return build_sequence(notes, self.lexicon, self.types, self.mapping, 1, self.frame, **kwargs)

    def test_legacy_config_and_missing_model(self):
        with tempfile.TemporaryDirectory() as root:
            for setting in (None, False, True):
                self.assertIsNone(_load_duration_model(root, setting, self.frame, 'S'))

    @patch('satb_singer.synthesizer._make_ort_session')
    def test_model_caps_slurs_and_rest_alignment(self, session):
        notes = [note('qing', 0, .4), note('-', .4, .8, 62),
                 note('a', 1, 1.4, 63), note('di', 1.4, 1.8), note('qing', 1.8, 2.2)]
        session.side_effect = [Mock(), Mock()]
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / 'dsdur'
            folder.mkdir()
            (folder / 'dsconfig.yaml').write_text(json.dumps(dict(
                sample_rate=44100, hop_size=512, phonemes='phones.json',
                linguistic='encoder.onnx', dur='dur.onnx')), encoding='utf-8')
            (folder / 'phones.json').write_text(json.dumps(self.mapping), encoding='utf-8')
            (folder / 'encoder.onnx').touch()
            (folder / 'dur.onnx').touch()
            model = _load_duration_model(root, True, self.frame, 'T1')
        model.encoder.run.return_value = [Mock(), Mock()]
        model.predictor.run.return_value = [np.array([[1, 4, 4, 1, 1, 5, 2, 1, 10, 1]])]
        plan = model.plan(notes, self.lexicon, self.types, .25, .5)
        self.assertEqual(plan, {0: (4, 3), 3: (3, 2), 4: (2, 1)})
        np.testing.assert_array_equal(model.predictor.run.call_args.args[1]['ph_midi'],
                                      [[0, 60, 60, 0, 63, 60, 60, 60, 60, 0]])
        old = self.sequence(notes)
        new = self.sequence(notes, onset_frames=plan, onset_ms={'zh/q': 128})
        for idx in (0, 1, 3, 4, 5):
            np.testing.assert_array_equal(old[idx], new[idx])
        self.assertEqual(new[2].sum(), old[2].sum())
        self.assertEqual(new[2][0, 1], 4)
        self.assertEqual(new[2][0, :2].sum(), old[2][0, 0] + 1)
        self.assertEqual(new[2][0, 3], old[2][0, 3])
        np.testing.assert_array_equal(np.add.reduceat(new[2][0], np.cumsum(new[5])-new[5][0]), new[6][0])

    def test_split_ian_keeps_nasal_tail(self):
        notes = [note('tian', 0, 2), note('qing', 2, 2.5)]
        result = self.sequence(notes, split_long_ian=True, onset_frames={0: (3, 2), 1: (4, 3)})
        self.assertEqual(result[2][0, 3], round(.10 / self.frame))
        self.assertEqual(result[2][0, 4], 4)
        self.assertEqual(result[2].sum(), result[3].size)
        np.testing.assert_array_equal(result[5], [[1, 3, 2, 1]])

    def test_tiny_gap_never_produces_zero_duration(self):
        notes = [note('a', 0, .2), note('qing', .21, .24)]
        result = self.sequence(notes, onset_frames={1: (4, 3)})
        self.assertTrue(np.all(result[2] > 0))
        self.assertEqual(result[2].sum(), result[3].size)
