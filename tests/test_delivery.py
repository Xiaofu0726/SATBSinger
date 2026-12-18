import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from satb_singer import synthesizer as synth


class DeliveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = {'sample_rate': 44100, 'voices': {
            'S': {'tag': 'high', 'pan': -1},
            'T': {'tag': 'tenor', 'rvc': {'model': 'test.pth'}, 'pan': 1, 'gain': .7},
        }, 'reverb_wet': .9, 'vocal_compress': True}
        t = np.arange(22050) / 44100
        self.voices = {'S1': (.1 * np.sin(2*np.pi*440*t)).astype('float32'),
                       'T2': (.2 * np.sin(2*np.pi*220*t)).astype('float32')}

    def read(self, relative):
        x, sr = sf.read(self.root / relative, dtype='float32')
        self.assertEqual(sr, 44100)
        self.assertEqual(len(x), 22050)
        self.assertTrue(np.isfinite(x).all())
        return x

    def test_archive_then_convert_then_process_then_mix(self):
        events = []
        process = synth.process_voice
        mix = synth.mix_stems

        def convert(x, sr, key, rvc, config):
            for v, name in [('S1', 'high'), ('T2', 'tenor')]:
                np.testing.assert_array_equal(self.read(f'raw/{v}_{name}_dry.wav'), self.voices[v])
            events.append('convert ' + key)
            return -x

        def channel(x, sr, key):
            events.append('process ' + key)
            source = self.voices[key]
            np.testing.assert_array_equal(x, -source if key == 'T2' else source)
            return process(x, sr, key)

        def combine(tracks, cfg, folder):
            events.append('mix')
            for key, y in tracks.items():
                np.testing.assert_array_equal(y, self.read(f'wav/{key}.wav'))
                self.assertEqual(self.read(f'mp3/{key}.mp3').ndim, 1)
            return mix(tracks, cfg, folder)

        with patch.object(synth, '_convert_voice', convert), patch.object(
                synth, 'process_voice', channel), patch.object(synth, 'mix_stems', combine):
            synth._finish_voices(self.voices.copy(), self.cfg, 'zh.yaml', self.root)
        self.assertEqual(events, ['convert T2', 'process S1', 'process T2', 'mix'])
        np.testing.assert_array_equal(self.read('T2_tenor_dry.wav'), -self.voices['T2'])
        self.assertFalse((self.root / 'SATB_hall_reverb_mix.wav').exists())
        stereo = self.read('SATB_dry_mix.wav')
        self.assertEqual(self.read('mp3/SATB_mix.mp3').shape, (22050, 2))
        for ch, name, gain in [(0, 'S1', 1), (1, 'T2', .7)]:
            y = self.read(f'wav/{name}.wav')
            expected = y * (.10 * gain / synth._active_rms(y))
            np.testing.assert_allclose(stereo[:, ch], expected, atol=1e-6)

    @patch('satb_singer.synthesizer._convert_voice')
    def test_skip_rvc_still_delivers_processed_solo(self, convert):
        original = self.voices['T2']
        synth._finish_voices({'T2': original}, self.cfg, 'zh.yaml', self.root, skip_rvc=True)
        convert.assert_not_called()
        np.testing.assert_array_equal(self.read('raw/T2_tenor_dry.wav'), original)
        np.testing.assert_array_equal(self.read('T2_tenor_dry.wav'), original)
        self.assertFalse(np.array_equal(self.read('wav/T2.wav'), original))
        self.assertTrue((self.root / 'mp3/T2.mp3').exists())
        self.assertFalse((self.root / 'SATB_dry_mix.wav').exists())

    @patch('satb_singer.synthesizer.process_voice', side_effect=ValueError('bad stem'))
    def test_failed_channel_does_not_mix(self, process):
        with self.assertRaisesRegex(ValueError, 'bad stem'):
            synth._finish_voices(self.voices, self.cfg, 'zh.yaml', self.root, skip_rvc=True)
        self.assertFalse((self.root / 'SATB_dry_mix.wav').exists())
        self.assertFalse((self.root / 'mp3/SATB_mix.mp3').exists())
