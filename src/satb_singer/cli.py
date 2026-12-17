import argparse
from satb_singer.synthesizer import synthesize_satb


def main():
    parser = argparse.ArgumentParser(prog='satb-singer', description='Offline Mandarin SATB DiffSinger ONNX synthesizer')
    sub = parser.add_subparsers(dest='command', required=True)

    p_synth = sub.add_parser('synth', help='Synthesize SATB dry tracks and choir mixes from lyrics_timeline.json')
    p_synth.add_argument('--timeline', required=True, help='Path to lyrics_timeline.json')
    p_synth.add_argument('--config', default='auto', help='Path to voice config yaml, or "auto" to resolve from timeline language/voice_pack')
    p_synth.add_argument('--out-dir', required=True, help='Output directory for WAV files')
    p_synth.add_argument('--voices', nargs='*', default=None, help='Optional subset of voices, e.g. S A T B1')

    args = parser.parse_args()
    if args.command == 'synth':
        synthesize_satb(args.timeline, args.config, args.out_dir, args.voices)


if __name__ == '__main__':
    main()
