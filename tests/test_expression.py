import unittest
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from satb_singer.synthesizer import _phrase_releases, build_sequence, mix_stems, shape_variance


class ExpressionTests(unittest.TestCase):
    def test_phrase_release_preserves_vowel_runs_and_written_rests(self):
        lexicon = {'la': ['l', 'a'], 'a': ['a'], 'o': ['o'], 'yu': ['zh/y0', 'v']}
        types = {'l': 'liquid', 'a': 'vowel', 'o': 'vowel', 'zh/y0': 'vowel'}
        def perform(seq):
            return _phrase_releases(seq, lexicon, types)

        notes = [
            dict(pinyin=py, start_sec=2*i, end_sec=2*i+2, dur_sec=2,
                 end_beat=4*i+4, dur_beat=4, phrase_end=True, is_slur=False)
            for i, py in enumerate(['la', 'a', 'o', 'a'])
        ]
        sung = perform(notes)
        self.assertEqual(notes[0]['end_sec'], 2)
        self.assertEqual(sung[0]['end_sec'], 1.85)
        self.assertEqual(sung[0]['dur_beat'], 3.7)
        self.assertEqual(sung[1:], notes[1:])
        self.assertEqual(perform(sung), sung)
        for change in [dict(phrase_end=False), dict(is_slur=True), dict(end_sec=1.9)]:
            pair = [dict(notes[0], **change), notes[1]]
            self.assertEqual(perform(pair), pair)
        for change in [dict(pinyin='yu'), dict(pinyin='la'), dict(is_slur=True), dict(dur_sec=.5)]:
            pair = [notes[0], dict(notes[1], **change)]
            self.assertEqual(perform(pair), pair)
        phrase = [dict(notes[0], phrase_end=False), *notes[1:]]
        self.assertEqual(perform(phrase)[1]['end_sec'], 3.85)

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
            # The active RMS gate excludes a larger fraction of the quieter sine.
            # Measure the gain relative to each tone after that normalization.
            def normalized_amplitude(wave, frequency):
                active = wave[np.abs(wave) > .008]
                return abs(np.fft.rfft(wave)[frequency]) / np.sqrt(np.mean(active ** 2))

            bass_gain = spectrum[110] / normalized_amplitude(originals['B1'], 110)
            soprano_gain = spectrum[440] / normalized_amplitude(originals['S'], 440)
            self.assertAlmostEqual(bass_gain / soprano_gain, .74, places=4)
            self.assertFalse((Path(folder) / 'SATB_hall_reverb_mix.wav').exists())
        for key in waves:
            np.testing.assert_array_equal(waves[key], originals[key])

    def test_onsets_keep_vowels_and_slurs_aligned(self):
        notes = [
            dict(pinyin=py, is_slur=py == '-', start_sec=start, end_sec=end, midi=midi, dur_beat=1)
            for py, start, end, midi in [('ting', 0, .5, 67), ('-', .5, 1, 70), ('tian', 1, 3, 65)]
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
