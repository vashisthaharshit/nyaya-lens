"""Download the official bare acts from India Code into data/raw/.
If a download fails (government sites are sometimes slow), open the URL in a
browser, save the PDF into data/raw/ with the same file name, and continue."""
from __future__ import annotations

import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nyaya import config  # noqa: E402

ACTS = {
    "bns_2023.pdf": "https://www.indiacode.nic.in/bitstream/123456789/20062/1/a202345.pdf",
    "bnss_2023.pdf": "https://indiacode.nic.in/bitstream/123456789/20099/3/a2023-46.pdf",
    "bsa_2023.pdf": "https://www.indiacode.nic.in/bitstream/123456789/20063/1/aa202347.pdf",
}


def main():
    config.RAW.mkdir(parents=True, exist_ok=True)
    for name, url in ACTS.items():
        dest = config.RAW / name
        if dest.exists() and dest.stat().st_size > 50_000:
            print(f"  have {name}")
            continue
        print(f"  downloading {name} ...", end=" ", flush=True)
        try:
            r = requests.get(url, timeout=120, headers={"User-Agent": "Mozilla/5.0 nyaya-lens"})
            r.raise_for_status()
            if not r.content.startswith(b"%PDF"):
                raise ValueError("response is not a PDF")
            dest.write_bytes(r.content)
            print(f"{len(r.content) // 1024} KB")
        except Exception as e:  # noqa: BLE001
            print(f"FAILED ({e}).\n    Download manually: {url}\n    and save it as data/raw/{name}")


if __name__ == "__main__":
    main()
