import io
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

URL = "https://m-selig.ae.illinois.edu/ads/archives/coord_seligFmt.zip"
DEST = Path("data/airfoils_uiuc")


def main():
    try:
        with urllib.request.urlopen(URL, timeout=60) as r:
            zf = zipfile.ZipFile(io.BytesIO(r.read()))
    except (urllib.error.URLError, zipfile.BadZipFile) as e:
        raise SystemExit(f"Download failed: {e}")

    entries = [n for n in zf.namelist() if n.lower().endswith(".dat")]
    if not entries:
        raise SystemExit("Download worked but the zip has no .dat files; old files left untouched")

    DEST.mkdir(parents=True, exist_ok=True)
    for old in DEST.glob("*.dat"):  # clear stale files only after a good download
        old.unlink()
    for name in entries:
        (DEST / Path(name).name).write_bytes(zf.read(name))

    saved = len(list(DEST.glob("*.dat")))
    print(f"{saved} airfoils saved to {DEST} ({len(entries)} in zip)")
    if saved != len(entries):
        print("Warning: duplicate filenames in the zip overwrote each other")


if __name__ == "__main__":
    main()