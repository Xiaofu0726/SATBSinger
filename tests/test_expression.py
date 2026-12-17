import unittest
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from satb_singer.synthesizer import build_sequence, mix_stems, shape_variance


class ExpressionTests(unittest.TestCase):
    def test_mix_applies_gain_after_rms_without_modifying_solo_tracks(self):
        t = np.arange(44100) / 44100
        waves = {'S': .2 * np.sin(2 * np.pi * 440 * t),
                 'B1': .05 * np.sin(2 * np.pi * 110 * t)}
        originals = {key: wave.copy() for key, wave in waves.items()}
        cfg = {'voices': {'S': {'gain': 1}, 'B1': {'gain': .74}}}
        with tempfile.TemporaryDirectory() as folder:
            mix_stems(waves, cfg, folder)
            mix, sr = sf.read(Path(folder) / 'SATB_dry_mix.wav')
            spectrum = np.abs(np.fft.rfft(mix[:, 0]))
            self.assertEqual(sr, 44100)
            self.assertAlmostEqual(spectrum[110] / spectrum[440], .74, places=4)
            self.assertTrue((Path(folder) / 'SATB_hall_reverb_mix.wav').exists())
        for key in waves:
            np.testing.assert_array_equal(waves[key], originals[key])

    def test_onsets_keep_vowels_and_slurs_aligned(self):
        notes = [
            dict(pinyin=py, is_slur=py == '-', end_sec=end, midi=midi, dur_beat=1)
            for py, end, midi in [('ting', .5, 67), ('-', 1, 70), ('tian', 3, 65)]
        ]
        lexicon = {'ting': ['zh/t', 'zh/ing'], 'tian': ['zh/t', 'zh/ian']}
        mapping = dict(SP=0, **{'zh/t': 1, 'zh/ing': 2, 'zh/ian': 3})
        args = notes, lexicon, {'zh/t': 'stop'}, mapping, 1, 512 / 44100
        old = build_sequence(*args)
        new = build_sequence(*args, onset_ms={'zh/t': 116})
        np.testing.assert_array_equal(new[0], [[0, 1, 2, 1, 3, 0]])
        np.testing.assert_array_equal(new[4], old[4])
        np.testing.assert_array_equal(new[2].cumsum()[[1, 3]], old[2].cumsum()[[1, 3]])
        self.assertTrue(np.all(new[2][0, [1, 3]] > old[2][0, [1, 3]]))
        self.assertEqual(new[6].sum(), new[4].size)

    def test_bass_softening_is_voiced_and_pitch_dependent(self):
        pitch = np.array([[48, 57, 57]], dtype=np.float32)
        data = dict(voicing=np.array([[-26, -26, -65]], dtype=np.float32),
                    tension=np.ones_like(pitch))
        cfg = dict(soften_above_midi=51, tension_offset=-1.8, voicing_knee_db=-32)
        out = shape_variance(data, cfg, pitch)
        for key in data:
            np.testing.assert_array_equal(shape_variance(data, {}, pitch)[key], data[key])
            self.assertLess(out[key][0, 1], out[key][0, 0])
            self.assertEqual(out[key][0, 2], data[key][0, 2])
