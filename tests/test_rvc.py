import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import yaml

from satb_singer.synthesizer import _convert_voice, _resolve_voice_entry


class VoiceConversionTests(unittest.TestCase):
    def test_zh_routes_soprano_tenor_and_bass_and_respects_exact_entries(self):
        path = Path(__file__).resolve().parents[1] / 'configs/voices/zh.yaml'
        voices = yaml.safe_load(path.read_text(encoding='utf-8'))['voices']
        for code in ('S', 'S1', 'S2', 'S3'):
            rvc = _resolve_voice_entry(voices, code)['rvc']
            self.assertTrue(rvc['model'].endswith('m4_zh_soprano1.pth'))
            self.assertTrue(rvc['index'].endswith('m4_zh_soprano1.index'))
            self.assertEqual(rvc['index_rate'], 0.30)
        for code in ('T', 'T1', 'T2', 'T3'):
            rvc = _resolve_voice_entry(voices, code)['rvc']
            self.assertTrue(rvc['model'].endswith('m4_zh_tenor1.pth'))
            self.assertTrue(rvc['index'].endswith('m4_zh_tenor1.index'))
            self.assertEqual(rvc['index_rate'], 0.30)
        for code in ('B', 'B1', 'B2'):
            self.assertTrue(_resolve_voice_entry(voices, code)['rvc']['model'].endswith('m4_zh_bass1.pth'))
        voices['B2'] = {'tag': 'other'}
        for code in ('A', 'A1', 'B2'):
            self.assertFalse(_resolve_voice_entry(voices, code).get('rvc'))

    @patch('satb_singer.synthesizer.subprocess.run')
    def test_no_model_preserves_original(self, run):
        wav = np.ones(10, dtype=np.float32)
        for config in (None, {}, {'model': '', 'index': 'missing.index'}):
            self.assertIs(_convert_voice(wav, 44100, 'B1', config, 'zh.yaml'), wav)
        run.assert_not_called()

    @patch('satb_singer.synthesizer.subprocess.run')
    def test_model_selection_and_alignment(self, run):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            wav = np.zeros(20, dtype=np.float32)
            config = {'model': 'voice.pth', 'index': 'voice.index'}

            def convert():
                return _convert_voice(wav, 44100, 'S', config, root / 'pack.yaml')

            def infer(cmd, check):
                self.assertTrue(check)
                self.assertEqual(cmd[cmd.index('--model') + 1], str(root / 'voice.pth'))
                self.assertEqual(cmd[cmd.index('--index') + 1], str(root / 'voice.index'))
                samples, rate = sf.read(cmd[cmd.index('--input') + 1])
                sf.write(cmd[cmd.index('--output') + 1], samples + 0.25, rate)

            run.side_effect = infer
            with self.assertRaises(FileNotFoundError):
                convert()
            for name in config.values():
                (root / name).touch()
            np.testing.assert_array_equal(convert(), wav + 0.25)
            run.assert_called_once()
            run.side_effect = lambda cmd, check: sf.write(cmd[-1], wav[:-1], 44100)
            with self.assertRaisesRegex(ValueError, 'Invalid RVC audio'):
                convert()
