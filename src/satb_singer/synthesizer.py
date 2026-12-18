import gc
import glob
import json
import os
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import onnxruntime as ort
import soundfile as sf
import yaml
from scipy.ndimage import gaussian_filter1d


def _make_ort_session(model_path: str) -> ort.InferenceSession:
    avail = ort.get_available_providers()
    if os.environ.get('SATB_USE_CPU') == '1':
        providers = ['CPUExecutionProvider']
    else:
        providers = [p for p in ('CUDAExecutionProvider', 'DmlExecutionProvider', 'CPUExecutionProvider') if p in avail]
        if not providers:
            providers = ['CPUExecutionProvider']
    opts = ort.SessionOptions()
    if 'DmlExecutionProvider' in providers:
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(model_path, sess_options=opts, providers=providers)

CODA_PHONEMES = {':n', ':g', ':i', ':u', 'n', 'N', 'ng', 'zh/N', 'zh/ng'}
GLIDE_PHONEMES = {'y', 'y0', 'j', 'w', 'w0', 'i_0', 'zh/y', 'zh/y0', 'zh/j', 'zh/w', 'zh/w0'}


def find_file(root, pattern):
    hits = glob.glob(os.path.join(root, '**', pattern), recursive=True)
    if not hits:
        raise FileNotFoundError(f'No file matching {pattern} in {root}')
    return hits[0]


def load_phoneme_map(base_dir, ph_rel):
    ph_file = os.path.join(base_dir, ph_rel)
    if ph_file.endswith('.json'):
        with open(ph_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    with open(ph_file, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]
    return {p: i for i, p in enumerate(lines)}


def load_lang_id(base_dir, dsconfig):
    if not dsconfig.get('use_lang_id'):
        return None
    lang_file = os.path.join(base_dir, dsconfig['languages'])
    with open(lang_file, 'r', encoding='utf-8') as f:
        langs = json.load(f)
    for k in ('zh', 'cmn', 'zh-CN'):
        if k in langs:
            return langs[k]
    return 0


def load_zh_dict(vb_root):
    dict_path = find_file(vb_root, 'dsdict-zh.yaml')
    with open(dict_path, 'r', encoding='utf-8') as f:
        d = yaml.safe_load(f)
    entries = {item['grapheme']: item['phonemes'] for item in d.get('entries', [])}
    sym_types = {item['symbol']: item.get('type', 'vowel') for item in d.get('symbols', [])}
    return entries, sym_types


def load_spk_embed(base_dir, dsconfig, preferred_names=('Standard', 'Soft')):
    speakers = dsconfig.get('speakers')
    if not speakers:
        return None
    chosen = speakers[0]
    for pref in preferred_names:
        for s in speakers:
            if pref.lower() in s.lower():
                chosen = s
                break
        else:
            continue
        break
    emb_path = os.path.join(base_dir, chosen + '.emb')
    if not os.path.exists(emb_path):
        emb_path = os.path.join(base_dir, chosen)
    return np.fromfile(emb_path, dtype=np.float32)


def resolve_phoneme_id(ph, ph_map):
    for cand in (ph, f'zh/{ph}', ph.split('/')[-1]):
        if cand in ph_map:
            return ph_map[cand]
    raise KeyError(f'Phoneme {ph!r} not found in phoneme map')


def midi_to_hz(midi_val):
    return 440.0 * (2.0 ** ((midi_val - 69.0) / 12.0))


def allocate_phoneme_frames(phs, sym_types, n_frames, frame_sec):
    k = len(phs)
    if k == 1:
        return [n_frames]
    is_vowel = [
        sym_types.get(p, 'vowel') == 'vowel' and p not in CODA_PHONEMES and p not in GLIDE_PHONEMES
        for p in phs
    ]
    durs = [0] * k
    rem = n_frames

    onset_end = 0
    while onset_end < k - 1 and not is_vowel[onset_end] and phs[onset_end] not in GLIDE_PHONEMES:
        onset_end += 1
    if onset_end > 0:
        c_each = min(max(3, int(round(0.065 / frame_sec))), max(1, (n_frames // 3) // onset_end))
        for i in range(onset_end):
            durs[i] = c_each
            rem -= c_each

    main_indices = []
    for i in range(onset_end, k):
        p = phs[i]
        if p in GLIDE_PHONEMES and i < k - 1:
            g_f = min(max(3, int(round(0.070 / frame_sec))), max(2, rem // 4))
            durs[i] = g_f
            rem -= g_f
        elif p in CODA_PHONEMES and i == k - 1:
            c_f = min(max(4, int(round(0.140 / frame_sec))), max(2, rem // 4))
            durs[i] = c_f
            rem -= c_f
        else:
            main_indices.append(i)

    if not main_indices:
        durs[k - 1] += rem
    else:
        base = rem // len(main_indices)
        extra = rem - base * len(main_indices)
        for idx_pos, i in enumerate(main_indices):
            durs[i] = base + (extra if idx_pos == 0 else 0)
    return durs


def build_sequence(notes, zh_dict, sym_types, ph_map, lang_id, frame_sec, pad_start_sec=0.25, pad_end_sec=0.50,
                   split_long_ian=False, onset_ms=None):
    tokens, langs, durs, pitch_chunks = [], [], [], []
    word_div, word_dur = [], []
    sp_id = resolve_phoneme_id('SP', ph_map)
    pad_start_frames = int(round(pad_start_sec / frame_sec))
    pad_end_frames = int(round(pad_end_sec / frame_sec))

    tokens.append(sp_id)
    langs.append(0)
    durs.append(pad_start_frames)
    word_div.append(1)
    word_dur.append(pad_start_frames)
    pitch_chunks.append(np.full(pad_start_frames, float(notes[0]['midi']), dtype=np.float32))

    cur_frame = 0
    n_notes = len(notes)
    i = 0
    while i < n_notes:
        # Insert SP rest when there is a gap before the next note
        target_start_frame = int(round(notes[i]['start_sec'] / frame_sec))
        if target_start_frame > cur_frame:
            gap = target_start_frame - cur_frame
            cur_frame = target_start_frame
            tokens.append(sp_id)
            langs.append(0)
            durs.append(gap)
            word_div.append(1)
            word_dur.append(gap)
            pitch_chunks.append(np.full(gap, float(notes[i]['midi']), dtype=np.float32))

        py = notes[i]['pinyin'].lower()
        phs = list(zh_dict[py])
        j = i + 1
        while j < n_notes and notes[j]['is_slur']:
            j += 1

        chain_total_frames = 0
        for idx in range(i, j):
            n = notes[idx]
            target_end_frame = int(round(n['end_sec'] / frame_sec))
            nf = max(2, target_end_frame - cur_frame)
            cur_frame += nf
            chain_total_frames += nf

            m_val = float(n['midi'])
            p_seg = np.full(nf, m_val, dtype=np.float32)
            if n['dur_beat'] >= 2.0:
                t_local = np.arange(nf) * frame_sec
                env = np.clip((t_local - 0.35) / 0.4, 0.0, 1.0) * np.clip((t_local[-1] - t_local) / 0.2, 0.0, 1.0)
                p_seg = (p_seg + 0.08 * env * np.sin(2 * np.pi * 5.2 * t_local)).astype(np.float32)
            pitch_chunks.append(p_seg)

        ph_frames = allocate_phoneme_frames(phs, sym_types, chain_total_frames, frame_sec)
        # Start selected Mandarin consonants earlier, keeping the vowel on its original frame.
        if onset_ms and len(phs) == 2 and phs[0] in onset_ms:
            target = round(onset_ms[phs[0]] / (1000 * frame_sec))
            extra = min(target - ph_frames[0], durs[-1] // 4)
            if extra > 0:
                durs[-1] -= extra
                word_dur[-1] -= extra
                ph_frames[0] += extra
        # Alemon: sustain the vowel and reserve only the final ~100 ms for /n/.
        if split_long_ian and phs[-1] == 'zh/ian' and chain_total_frames * frame_sec > 1.4:
            tail = max(1, round(0.10 / frame_sec))
            phs[-1:] = ['zh/ie', 'zh/n']
            ph_frames[-1:] = [ph_frames[-1] - tail, tail]
        word_div.append(len(phs))
        word_dur.append(int(sum(ph_frames)))
        for p, df in zip(phs, ph_frames):
            tokens.append(resolve_phoneme_id(p, ph_map))
            langs.append(lang_id if lang_id is not None else 0)
            durs.append(df)
        i = j

    tokens.append(sp_id)
    langs.append(0)
    durs.append(pad_end_frames)
    word_div.append(1)
    word_dur.append(pad_end_frames)
    pitch_chunks.append(np.full(pad_end_frames, float(notes[-1]['midi']), dtype=np.float32))

    pitch_midi = gaussian_filter1d(np.concatenate(pitch_chunks), sigma=1.8).astype(np.float32)
    f0_hz = midi_to_hz(pitch_midi).astype(np.float32)

    assert int(sum(durs)) == len(pitch_midi)
    return (
        np.array([tokens], dtype=np.int64),
        np.array([langs], dtype=np.int64),
        np.array([durs], dtype=np.int64),
        pitch_midi[None, :],
        f0_hz[None, :],
        np.array([word_div], dtype=np.int64),
        np.array([word_dur], dtype=np.int64),
    )


def predict_variance(vb_root, notes, zh_dict, sym_types, preferred_spk, frame_sec, pad_start_sec, pad_end_sec,
                     split_long_ian=False, onset_ms=None):
    var_dir = os.path.join(vb_root, 'dsvariance')
    with open(os.path.join(var_dir, 'dsconfig.yaml'), 'r', encoding='utf-8') as f:
        vcfg = yaml.safe_load(f)

    ph_map = load_phoneme_map(var_dir, vcfg['phonemes'])
    lang_id = load_lang_id(var_dir, vcfg)
    spk_emb = load_spk_embed(var_dir, vcfg, preferred_spk)

    tokens, langs, durs, pitch_midi, _, word_div, word_dur = build_sequence(
        notes, zh_dict, sym_types, ph_map, lang_id, frame_sec, pad_start_sec, pad_end_sec, split_long_ian, onset_ms
    )
    n_frames = pitch_midi.shape[1]

    ling_sess = _make_ort_session(os.path.join(var_dir, vcfg['linguistic']))
    ling_in = {i.name: i for i in ling_sess.get_inputs()}
    l_feeds = {'tokens': tokens}
    if 'ph_dur' in ling_in:
        l_feeds['ph_dur'] = durs
    if 'word_div' in ling_in:
        l_feeds['word_div'] = word_div
    if 'word_dur' in ling_in:
        l_feeds['word_dur'] = word_dur
    if 'languages' in ling_in:
        l_feeds['languages'] = langs
    encoder_out = ling_sess.run(None, l_feeds)[0]

    var_sess = _make_ort_session(os.path.join(var_dir, vcfg['variance']))
    var_in = {i.name: i for i in var_sess.get_inputs()}
    v_feeds = {
        'encoder_out': encoder_out,
        'ph_dur': durs,
        'pitch': pitch_midi,
        'steps': np.array(20, dtype=np.int64),
    }
    n_retake = 0
    for k in ('energy', 'breathiness', 'voicing', 'tension'):
        if k in var_in:
            v_feeds[k] = np.zeros((1, n_frames), dtype=np.float32)
            n_retake += 1
    if 'retake' in var_in:
        v_feeds['retake'] = np.ones((1, n_frames, n_retake), dtype=bool)
    if 'spk_embed' in var_in:
        emb_dim = var_in['spk_embed'].shape[-1]
        if spk_emb is not None and len(spk_emb) == emb_dim:
            v_feeds['spk_embed'] = np.broadcast_to(spk_emb[None, None, :], (1, n_frames, emb_dim)).copy()
        else:
            v_feeds['spk_embed'] = np.zeros((1, n_frames, emb_dim), dtype=np.float32)

    out_names = [o.name for o in var_sess.get_outputs()]
    outs = var_sess.run(None, v_feeds)
    return {name.replace('_pred', ''): val.astype(np.float32) for name, val in zip(out_names, outs)}


def shape_variance(predictions, voice, pitch_midi):
    """Soften projected vowels before acoustic inference, preserving unvoiced frames."""
    result = predictions.copy()
    if 'voicing' in result:
        db = result['voicing']
        if 'voicing_knee_db' in voice:
            excess = np.maximum(db - float(voice['voicing_knee_db']), 0.0)
            result['voicing'] = db - 0.60 * excess
        if 'tension' in result and 'tension_offset' in voice:
            weight = np.clip((db + 50.0) / 16.0, 0.0, 1.0)
            result['tension'] = result['tension'] + weight * float(voice['tension_offset'])
        if 'breathiness' in result and 'breathiness_offset' in voice:
            weight = np.clip((db + 50.0) / 16.0, 0.0, 1.0)
            result['breathiness'] = result['breathiness'] + weight * float(voice['breathiness_offset'])
        if 'soften_above_midi' in voice:
            # Ease into the upper register over six semitones, leaving consonants alone.
            upper = np.clip((pitch_midi - float(voice['soften_above_midi'])) / 6.0, 0.0, 1.0)
            upper *= np.clip((db + 50.0) / 16.0, 0.0, 1.0)
            result['voicing'] = result['voicing'] - 2.5 * upper
            if 'tension' in result:
                result['tension'] = result['tension'] - 1.2 * upper
    return result


def simple_hall_reverb(stereo, sr=44100, wet=0.22):
    delays_ms = [29.7, 37.1, 41.1, 43.7, 53.3, 61.9]
    decays = [0.74, 0.71, 0.68, 0.66, 0.62, 0.58]
    n = stereo.shape[0]
    tail = int(sr * 1.5)
    out = np.zeros((n + tail, 2), dtype=np.float32)
    out[:n] = stereo
    rev = np.zeros_like(out)
    for ch in range(2):
        sig = np.pad(stereo[:, ch], (0, tail))
        acc = np.zeros_like(sig)
        for dms, g in zip(delays_ms, decays):
            d = int(sr * (dms + ch * 1.7) / 1000.0)
            y = np.zeros_like(sig)
            for k in range(1, 14):
                shift = k * d
                if shift >= len(sig):
                    break
                y[shift:] += (g ** k) * sig[:-shift]
            acc += y
        rev[:, ch] = gaussian_filter1d(acc / len(delays_ms), sigma=2.5)
    mixed = (1.0 - wet) * out + wet * rev
    peak = np.max(np.abs(mixed)) + 1e-8
    if peak > 0.95:
        mixed = mixed * (0.95 / peak)
    return mixed


def _phrase_releases(notes, zh_dict, sym_types):
    """Separate sustained vowel entrances after text, preserving vowel-only phrases."""
    def vowel_entry(note):
        phones = zh_dict.get(note['pinyin'].lower())
        return bool(phones and phones[0] not in GLIDE_PHONEMES
                    and sym_types.get(phones[0]) == 'vowel')

    performed = list(notes)
    has_onset = False
    for i, (prev, cur) in enumerate(zip(notes, notes[1:])):
        if not prev.get('is_slur') and not vowel_entry(prev):
            has_onset = True
        gap = cur['start_sec'] - prev['end_sec']
        if not prev.get('phrase_end') and gap <= 0.002:
            continue
        release = has_onset and prev.get('phrase_end') and abs(gap) <= 0.002
        has_onset = False
        if not release or prev.get('is_slur') or cur.get('is_slur') or not vowel_entry(cur):
            continue
        if min(prev['dur_sec'], cur['dur_sec']) < 1.5:
            continue
        release_beats = 0.15 * prev['dur_beat'] / prev['dur_sec']
        performed[i] = dict(prev, end_sec=round(prev['end_sec'] - 0.15, 4),
                            dur_sec=round(prev['dur_sec'] - 0.15, 4),
                            end_beat=round(prev['end_beat'] - release_beats, 4),
                            dur_beat=round(prev['dur_beat'] - release_beats, 4))
    return performed


def split_note_phrases(notes, min_phrase_sec=8.0, max_phrase_sec=22.0, min_gap_sec=0.20):
    """Split a long note list into phrases at rest boundaries (never splitting inside a slur chain)."""
    if not notes or notes[-1]['end_sec'] <= max_phrase_sec:
        return [notes]
    phrases = []
    cur = []
    seg_start = notes[0]['start_sec']
    for idx, n in enumerate(notes):
        if cur and not n.get('is_slur', False):
            gap = n['start_sec'] - cur[-1]['end_sec']
            seg_len = cur[-1]['end_sec'] - seg_start
            if (gap >= min_gap_sec and seg_len >= min_phrase_sec) or (gap >= 0.05 and seg_len >= max_phrase_sec):
                phrases.append(cur)
                cur = []
                seg_start = n['start_sec']
        cur.append(n)
    if cur:
        phrases.append(cur)
    return phrases


def _run_var_and_acoustic(notes_seg, vb_root, dsconfig, zh_dict, sym_types, preferred_spk,
                          vcfg, frame_sec, pad_start, pad_end, steps,
                          ling_sess, var_sess, vcfg_ds, v_ph_map, v_lang_id, v_spk_emb,
                          ac_sess, ac_ph_map, ac_lang_id, ac_spk_emb, voc_sess):
    split_long_ian = vcfg.get('split_long_ian', False)
    onset_ms = vcfg.get('onset_ms')

    # 1. dsvariance
    v_tokens, v_langs, v_durs, v_pitch_midi, _, v_word_div, v_word_dur = build_sequence(
        notes_seg, zh_dict, sym_types, v_ph_map, v_lang_id, frame_sec, pad_start, pad_end, split_long_ian, onset_ms
    )
    vn_frames = v_pitch_midi.shape[1]
    ling_in = {i.name: i for i in ling_sess.get_inputs()}
    l_feeds = {'tokens': v_tokens}
    if 'ph_dur' in ling_in:
        l_feeds['ph_dur'] = v_durs
    if 'word_div' in ling_in:
        l_feeds['word_div'] = v_word_div
    if 'word_dur' in ling_in:
        l_feeds['word_dur'] = v_word_dur
    if 'languages' in ling_in:
        l_feeds['languages'] = v_langs
    encoder_out = ling_sess.run(None, l_feeds)[0]

    var_in = {i.name: i for i in var_sess.get_inputs()}
    v_feeds = {
        'encoder_out': encoder_out,
        'ph_dur': v_durs,
        'pitch': v_pitch_midi,
        'steps': np.array(20, dtype=np.int64),
    }
    n_retake = 0
    for k in ('energy', 'breathiness', 'voicing', 'tension'):
        if k in var_in:
            v_feeds[k] = np.zeros((1, vn_frames), dtype=np.float32)
            n_retake += 1
    if 'retake' in var_in:
        v_feeds['retake'] = np.ones((1, vn_frames, n_retake), dtype=bool)
    if 'spk_embed' in var_in:
        emb_dim = var_in['spk_embed'].shape[-1]
        if v_spk_emb is not None and len(v_spk_emb) == emb_dim:
            v_feeds['spk_embed'] = np.broadcast_to(v_spk_emb[None, None, :], (1, vn_frames, emb_dim)).copy()
        else:
            v_feeds['spk_embed'] = np.zeros((1, vn_frames, emb_dim), dtype=np.float32)
    out_names = [o.name for o in var_sess.get_outputs()]
    outs = var_sess.run(None, v_feeds)
    var_preds = {name.replace('_pred', ''): val.astype(np.float32) for name, val in zip(out_names, outs)}

    # 2. acoustic
    tokens, langs, durs, pitch_midi, f0, _, _ = build_sequence(
        notes_seg, zh_dict, sym_types, ac_ph_map, ac_lang_id, frame_sec, pad_start, pad_end, split_long_ian, onset_ms
    )
    var_preds = shape_variance(var_preds, vcfg, pitch_midi)
    n_frames = f0.shape[1]
    in_names = {i.name: i for i in ac_sess.get_inputs()}
    feeds = {'tokens': tokens, 'durations': durs, 'f0': f0}
    if 'languages' in in_names:
        feeds['languages'] = langs
    for k in ('breathiness', 'voicing', 'tension', 'energy'):
        if k in in_names:
            if k not in var_preds:
                raise ValueError(f'Missing dsvariance prediction for {k}')
            feeds[k] = var_preds[k]
    if 'gender' in in_names:
        feeds['gender'] = np.full((1, n_frames), float(vcfg.get('gender', 0.0)), dtype=np.float32)
    if 'velocity' in in_names:
        feeds['velocity'] = np.full((1, n_frames), 1.0, dtype=np.float32)
    if 'spk_embed' in in_names:
        emb_dim = in_names['spk_embed'].shape[-1]
        if ac_spk_emb is not None and len(ac_spk_emb) == emb_dim:
            feeds['spk_embed'] = np.broadcast_to(ac_spk_emb[None, None, :], (1, n_frames, emb_dim)).copy()
        else:
            feeds['spk_embed'] = np.zeros((1, n_frames, emb_dim), dtype=np.float32)
    if 'depth' in in_names:
        req_depth = float(vcfg.get('depth', 1.0))
        feeds['depth'] = np.array(min(req_depth, float(dsconfig.get('max_depth', 1.0))), dtype=np.float32)
    if 'steps' in in_names:
        feeds['steps'] = np.array(steps, dtype=np.int64)

    mel = ac_sess.run(None, feeds)[0]
    wav = np.asarray(voc_sess.run(None, {'mel': mel, 'f0': f0})[0][0], dtype=np.float32)
    return wav


def resolve_voice_config(timeline_path, config_path=None, registry_path='configs/voice_registry.yaml'):
    """Resolve language-isolated voice config from timeline's language/voice_pack when config_path is None or 'auto'."""
    if config_path and str(config_path).lower() != 'auto':
        return config_path
    with open(timeline_path, 'r', encoding='utf-8') as f:
        tl = json.load(f)
    with open(registry_path, 'r', encoding='utf-8') as f:
        reg = yaml.safe_load(f)
    lang = str(tl.get('language') or reg.get('default_language', 'zh')).strip().lower()
    pack_id = str(tl.get('voice_pack') or lang).strip().lower()
    packs = reg.get('packs', {})
    if pack_id not in packs:
        raise ValueError(f"Unknown voice_pack '{pack_id}' (language='{lang}'). Available packs: {list(packs.keys())}")
    pack = packs[pack_id]
    if pack.get('status') == 'placeholder':
        raise ValueError(f"Voice pack '{pack_id}' ({pack.get('label', '')}) is not configured yet. Please configure its 4 voicebanks in {pack.get('config')}.")
    resolved = pack['config']
    print(f"[VoicePack] language={lang}, voice_pack={pack_id} -> {resolved}", flush=True)
    return resolved


def _resolve_voice_entry(voices_cfg, voice_code):
    """Match exact voice code (e.g. B1) or fall back to its base SATB group (S/A/T/B)."""
    if voice_code in voices_cfg:
        return voices_cfg[voice_code]
    base = voice_code[0].upper() if voice_code else ''
    if base in voices_cfg:
        return voices_cfg[base]
    # Legacy fallback: e.g. B -> B1
    if base == 'B' and 'B1' in voices_cfg:
        return voices_cfg['B1']
    raise KeyError(f"No voice config found for '{voice_code}' (base '{base}') in {list(voices_cfg.keys())}")


def _convert_voice(wav, sr, voice, rvc, config_path):
    """Run the voice's optional converter once, after assembling all phrases."""
    if not rvc or not rvc.get('model'):
        return wav

    script = (Path(__file__).resolve().parents[2] / '.agents' / 'skills'
              / 'rvc-choir-voice-train' / 'scripts' / 'rvc_convert_stem.py')
    python = rvc.get('python', r'D:\Tools\rvc_train_venv\Scripts\python.exe')
    cmd = [python, str(script), '--device', rvc.get('device', 'cuda:0'),
           '--index-rate', str(rvc.get('index_rate', 0.30) if rvc.get('index') else 0)]
    for key in ('model', 'index'):
        if rvc.get(key):
            path = (Path(config_path).parent / rvc[key]).resolve()
            if not path.is_file():
                raise FileNotFoundError(f'[{voice}] RVC {key} missing: {path}')
            cmd.extend(['--' + key, str(path)])

    print(f'[{voice}] RVC -> {rvc["model"]}', flush=True)
    with tempfile.TemporaryDirectory(prefix='satb_rvc_') as tmp:
        source = Path(tmp) / 'source.wav'
        target = Path(tmp) / 'converted.wav'
        sf.write(source, wav, sr, subtype='FLOAT')
        try:
            subprocess.run(cmd + ['--input', str(source), '--output', str(target)], check=True)
            converted, rate = sf.read(target, dtype='float32')
        except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
            raise RuntimeError(f'[{voice}] RVC failed for {rvc["model"]}: {exc}') from exc
    if rate != sr or converted.shape != wav.shape or not np.isfinite(converted).all():
        raise ValueError(f'[{voice}] Invalid RVC audio: {rate} Hz, shape={converted.shape}')
    return converted


def synthesize_satb(timeline_path, config_path, out_dir, voices_filter=None, skip_rvc=False):
    config_path = resolve_voice_config(timeline_path, config_path)
    with open(timeline_path, 'r', encoding='utf-8') as f:
        tl = json.load(f)
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    os.makedirs(out_dir, exist_ok=True)
    models_root = cfg['models_root']
    sr = int(cfg.get('sample_rate', 44100))
    hop = int(cfg.get('hop_size', 512))
    frame_sec = hop / sr
    pad_start = float(cfg.get('pad_start_sec', 0.25))
    pad_end = float(cfg.get('pad_end_sec', 0.50))
    steps = int(cfg.get('steps', 25))
    total_sec = float(tl.get('total_seconds', 0.0))

    target_voices = voices_filter or list(tl['voices'].keys())
    wavs = {}

    for v in target_voices:
        vcfg = _resolve_voice_entry(cfg['voices'], v)
        vb_root = os.path.join(models_root, vcfg['vb_rel'])
        voc_path = os.path.join(models_root, vcfg['vocoder_rel'])
        preferred_spk = tuple(vcfg.get('preferred_spk', ['Standard']))
        notes = tl['voices'][v]['notes']

        with open(os.path.join(vb_root, 'dsconfig.yaml'), 'r', encoding='utf-8') as f:
            dsconfig = yaml.safe_load(f)
        var_dir = os.path.join(vb_root, 'dsvariance')
        with open(os.path.join(var_dir, 'dsconfig.yaml'), 'r', encoding='utf-8') as f:
            vcfg_ds = yaml.safe_load(f)

        zh_dict, sym_types = load_zh_dict(vb_root)
        notes = _phrase_releases(notes, zh_dict, sym_types)
        v_ph_map = load_phoneme_map(var_dir, vcfg_ds['phonemes'])
        v_lang_id = load_lang_id(var_dir, vcfg_ds)
        v_spk_emb = load_spk_embed(var_dir, vcfg_ds, preferred_spk)
        ling_sess = _make_ort_session(os.path.join(var_dir, vcfg_ds['linguistic']))
        var_sess = _make_ort_session(os.path.join(var_dir, vcfg_ds['variance']))

        ac_ph_map = load_phoneme_map(vb_root, dsconfig['phonemes'])
        ac_lang_id = load_lang_id(vb_root, dsconfig)
        ac_spk_emb = load_spk_embed(vb_root, dsconfig, preferred_spk)
        acoustic_path = os.path.join(vb_root, dsconfig['acoustic'])
        ac_sess = _make_ort_session(acoustic_path)
        voc_sess = _make_ort_session(voc_path)

        phrases = split_note_phrases(notes)
        if len(phrases) == 1:
            print(f'[{v}] Synthesizing single phrase ({len(notes)} notes)...', flush=True)
            wav = _run_var_and_acoustic(
                notes, vb_root, dsconfig, zh_dict, sym_types, preferred_spk,
                vcfg, frame_sec, pad_start, pad_end, steps,
                ling_sess, var_sess, vcfg_ds, v_ph_map, v_lang_id, v_spk_emb,
                ac_sess, ac_ph_map, ac_lang_id, ac_spk_emb, voc_sess
            )
        else:
            song_end = max(total_sec, notes[-1]['end_sec'])
            total_samples = int(round((pad_start + song_end + pad_end) * sr))
            wav = np.zeros(total_samples, dtype=np.float32)
            seg_pad_s = 0.25
            seg_pad_e = 0.35
            pad_s_samples = int(round(seg_pad_s * sr))
            print(f'[{v}] Synthesizing {len(phrases)} phrases ({len(notes)} notes)...', flush=True)
            for p_idx, p_notes in enumerate(phrases, 1):
                offset_sec = p_notes[0]['start_sec']
                shifted = [
                    {**n, 'start_sec': max(0.0, n['start_sec'] - offset_sec),
                     'end_sec': max(0.02, n['end_sec'] - offset_sec)}
                    for n in p_notes
                ]
                seg_wav = _run_var_and_acoustic(
                    shifted, vb_root, dsconfig, zh_dict, sym_types, preferred_spk,
                    vcfg, frame_sec, seg_pad_s, seg_pad_e, steps,
                    ling_sess, var_sess, vcfg_ds, v_ph_map, v_lang_id, v_spk_emb,
                    ac_sess, ac_ph_map, ac_lang_id, ac_spk_emb, voc_sess
                )
                # Place segment so its t=0 aligns with (pad_start + offset_sec)
                dest_start = int(round((pad_start + offset_sec) * sr)) - pad_s_samples
                src_start = 0
                if dest_start < 0:
                    src_start = -dest_start
                    dest_start = 0
                copy_len = min(len(seg_wav) - src_start, total_samples - dest_start)
                if copy_len > 0:
                    # Gentle 15ms fade-in/out on padding edges to prevent clicks
                    fade = min(int(0.015 * sr), copy_len // 4)
                    chunk = seg_wav[src_start:src_start + copy_len].copy()
                    if fade > 0:
                        chunk[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
                        chunk[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                    wav[dest_start:dest_start + copy_len] += chunk
                print(f'[{v}] Phrase {p_idx}/{len(phrases)} ({offset_sec:.1f}s - {p_notes[-1]["end_sec"]:.1f}s) done', flush=True)

        del ling_sess, var_sess, ac_sess, voc_sess
        gc.collect()

        peak = np.max(np.abs(wav)) + 1e-8
        if peak > 0.95:
            wav = wav * (0.95 / peak)

        if not skip_rvc:
            wav = _convert_voice(wav, sr, v, vcfg.get('rvc'), config_path)
        out_path = os.path.join(out_dir, f'{v}_{vcfg["tag"]}_dry.wav')
        sf.write(out_path, wav, sr)
        print(f'[{v}] Saved {out_path} ({len(wav)/sr:.2f}s)', flush=True)
        wavs[v] = wav

    if len(wavs) > 1:
        mix_stems(wavs, cfg, out_dir)


def _active_rms(w, thresh=0.008):
    """Compute RMS over active (non-silent) samples so long rests do not inflate voice gain."""
    w = np.asarray(w, dtype=np.float32)
    active = w[np.abs(w) > thresh]
    if active.size > 0:
        return float(np.sqrt(np.mean(active ** 2)) + 1e-8)
    return float(np.sqrt(np.mean(w ** 2)) + 1e-8)


def compress_vocal(w, sr=44100, threshold_db=-18.0, ratio=2.5):
    """Gentle RMS vocal compressor to stabilize phrase dynamics before mixing."""
    w = np.asarray(w, dtype=np.float32)
    rms = _active_rms(w)
    norm = w / rms * 0.10  # normalize active vocal level to -20 dBFS before thresholding
    win = max(1, int(sr * 0.025))
    env = np.sqrt(gaussian_filter1d(norm ** 2, sigma=win) + 1e-12)
    env_db = 20.0 * np.log10(env + 1e-8)
    over_db = np.maximum(env_db - threshold_db, 0.0)
    gain_db = -over_db * (1.0 - 1.0 / ratio)
    gain = 10.0 ** (gain_db / 20.0)
    return (norm * gain).astype(np.float32)


def mix_stems(wavs, cfg, out_dir):
    """Mix aligned dry stems with the same settings as a full synthesis run."""
    sr = int(cfg.get('sample_rate', 44100))
    reverb_wet = float(cfg.get('reverb_wet', 0.22))
    use_compress = bool(cfg.get('vocal_compress', False))
    comp_thresh = float(cfg.get('compress_threshold_db', -18.0))
    comp_ratio = float(cfg.get('compress_ratio', 2.5))
    if wavs:
        max_len = max(len(w) for w in wavs.values())
        dry_mix = np.zeros((max_len, 2), dtype=np.float32)
        for v, w in wavs.items():
            vcfg = _resolve_voice_entry(cfg['voices'], v)
            if len(w) < max_len:
                w = np.pad(w, (0, max_len - len(w)))
            if use_compress:
                w = compress_vocal(w, sr, threshold_db=comp_thresh, ratio=comp_ratio)
            rms = _active_rms(w)
            w = w * (0.10 / rms) * float(vcfg.get('gain', 1.0))
            pan = float(vcfg.get('pan', 0.0))
            dry_mix[:, 0] += w * np.cos((pan + 1) * np.pi / 4)
            dry_mix[:, 1] += w * np.sin((pan + 1) * np.pi / 4)
        peak = np.max(np.abs(dry_mix)) + 1e-8
        if peak > 0.92:
            dry_mix = dry_mix * (0.92 / peak)

        dry_path = os.path.join(out_dir, 'SATB_dry_mix.wav')
        sf.write(dry_path, dry_mix, sr)
        print(f'Saved {dry_path}')

        rev_mix = simple_hall_reverb(dry_mix, sr, wet=reverb_wet)
        rev_path = os.path.join(out_dir, 'SATB_hall_reverb_mix.wav')
        sf.write(rev_path, rev_mix, sr)
        print(f'Saved {rev_path}')
