"""Extract a single Mandarin speaker subset from remote HuggingFace M4Singer ZIP via HTTP Range requests."""
import argparse
import io
import os
import urllib.request
import zipfile


class RemoteRangeFile(io.RawIOBase):
    def __init__(self, url: str, proxy: str | None = None):
        handlers = [urllib.request.ProxyHandler({"http": proxy, "https": proxy})] if proxy else []
        self.opener = urllib.request.build_opener(*handlers)
        self.opener.addheaders = [("User-Agent", "Mozilla/5.0")]
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with self.opener.open(req, timeout=30) as resp:
            cr = resp.headers.get("Content-Range", "")
            self.size = int(cr.split("/")[-1])
            self.final_url = resp.geturl()
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if n == 0 or self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.size - 1, self.pos + n - 1)
        req = urllib.request.Request(self.final_url, headers={"Range": f"bytes={self.pos}-{end}"})
        with self.opener.open(req, timeout=60) as resp:
            data = resp.read()
        self.pos += len(data)
        return data


def main():
    ap = argparse.ArgumentParser(description="Range-extract one M4Singer speaker WAV subset from HuggingFace.")
    ap.add_argument("--speaker", required=True, help="Speaker folder prefix, e.g. m4_bass_1, m4_soprano_1, m4_alto_1, m4_tenor_2")
    ap.add_argument("--count", type=int, default=120, help="Max WAV files to extract (120 ≈ 9-12 min)")
    ap.add_argument("--out-dir", required=True, help="Output directory for extracted WAVs")
    ap.add_argument("--proxy", default="http://127.0.0.1:7897", help="HTTP/HTTPS proxy URL (empty to disable)")
    ap.add_argument("--url", default="https://huggingface.co/datasets/umoubuton/m4singer/resolve/main/m4_opencpop.zip")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rf = RemoteRangeFile(args.url, proxy=args.proxy or None)
    prefix = args.speaker.lower().rstrip("/") + "/"

    with zipfile.ZipFile(rf) as zf:
        wavs = [n for n in zf.namelist() if n.lower().startswith(prefix) and n.lower().endswith(".wav")]
        print(f"Found {len(wavs)} WAVs for speaker '{args.speaker}'", flush=True)
        if not wavs:
            raise SystemExit(f"No WAVs found matching prefix '{prefix}'")
        selected = wavs[:args.count]
        total_bytes = 0
        for i, name in enumerate(selected, 1):
            dst = os.path.join(args.out_dir, f"{i:04d}_{os.path.basename(name)}")
            if os.path.exists(dst) and os.path.getsize(dst) > 1000:
                total_bytes += os.path.getsize(dst)
                continue
            data = zf.read(name)
            with open(dst, "wb") as f:
                f.write(data)
            total_bytes += len(data)
            if i % 20 == 0 or i == len(selected):
                print(f"  Extracted {i}/{len(selected)} ({total_bytes / 1024 / 1024:.1f} MB)", flush=True)
    print(f"DONE: {len(selected)} files saved to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
