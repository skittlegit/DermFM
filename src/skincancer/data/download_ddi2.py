"""Download DDI-2 from Redivis (Stanford AIMI; data access approval needed).

    python -m skincancer.data.download_ddi2

DDI-2 (Chang et al., J Invest Dermatol 2024, doi:10.1016/j.jid.2024.09.018): 665 clinical
photos of 550 self-identified Asian patients at Stanford dermatology, histopathology-confirmed.
Stanford School of Medicine Research Use Agreement: non-commercial research only; never shared,
redistributed or shown in figures, like DDI. Test-only in this project.

Credentials are cached in ~/.redivis (sign-in through the browser on the first run), never in
the repo. Saves the spreadsheet and every photo, each verified against Redivis's MD5, to
data/raw/ddi2/ (git-ignored).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

DATASET = "ddi2_diverse_dermatology_images_2:6f7f"
SHEET = "final_ddi2_asian_spreadsheet:kj9g"
PHOTOS = "Final DDI2 Asian Photos (no metadata)"


def main(argv=None):
    import redivis

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/raw/ddi2")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    ds = redivis.organization("AIMI").dataset(DATASET)
    ds.get()
    if ds.properties.get("accessLevel") not in ("data", "edit"):
        raise SystemExit(f"no data access yet (level: {ds.properties.get('accessLevel')}); "
                         f"apply at {ds.properties.get('url')}")
    ds.table(SHEET).to_pandas_dataframe().to_csv(out / "ddi2_metadata.csv", index=False)
    files = ds.table(PHOTOS)
    index = files.to_pandas_dataframe()
    index.to_csv(out / "file_index.csv", index=False)
    errors: list[str] = []

    def get(r) -> str | None:
        dest = out / "images" / r.file_name
        want = base64.b64decode(r.md5_hash).hex()
        if dest.exists() and hashlib.md5(dest.read_bytes()).hexdigest() == want:
            return None
        for _ in range(3):
            try:
                data = files.file(r.file_name).read()
                if hashlib.md5(data).hexdigest() == want:
                    dest.write_bytes(data)
                    return None
                errors.append(f"{r.file_name}: md5 mismatch")
            except Exception as e:  # noqa: BLE001 - transient network errors: retry
                errors.append(f"{r.file_name}: {type(e).__name__}: {e}"[:300])
        return r.file_name

    with ThreadPoolExecutor(args.workers) as ex:
        failed = [f for f in tqdm(ex.map(get, index.itertuples()), total=len(index)) if f]
    print(f"{len(index) - len(failed)} photos ok (md5-verified), {len(failed)} failed")
    if errors:
        print("first errors:", *errors[:3], sep="\n  ")


if __name__ == "__main__":
    main()
