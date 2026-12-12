#!/usr/bin/env python3
"""Download U.S. public-domain workplace safety PDFs (OSHA / NIOSH).

Vertical lean: construction, LOTO, confined space, hazcom, machine guarding,
fall prevention, plant/process safety. Customer manuals go in data/raw/custom/.

NIOSH live CDN often 403s; archived CDC mirrors are used where needed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

SEED = [
    # --- general / programs ---
    ("osha", "osha3071-job-hazard-analysis.pdf", "https://www.osha.gov/sites/default/files/publications/osha3071.pdf"),
    ("osha", "osha3088-workplace-emergencies.pdf", "https://www.osha.gov/sites/default/files/publications/osha3088.pdf"),
    ("osha", "osha2254-training-requirements.pdf", "https://www.osha.gov/sites/default/files/publications/osha2254.pdf"),
    ("osha", "osha3148-workplace-violence.pdf", "https://www.osha.gov/sites/default/files/publications/osha3148.pdf"),
    ("osha", "osha3151-ppe.pdf", "https://www.osha.gov/sites/default/files/publications/osha3151.pdf"),
    ("osha", "osha3021-workers-rights.pdf", "https://www.osha.gov/sites/default/files/publications/osha3021.pdf"),
    ("osha", "osha3885-recommended-practices-safety-health-programs.pdf", "https://www.osha.gov/sites/default/files/publications/OSHA3885.pdf"),
    ("osha", "osha3302-all-about-osha.pdf", "https://www.osha.gov/sites/default/files/publications/osha3302.pdf"),
    # --- electrical / LOTO ---
    ("osha", "osha3075-controlling-electrical-hazards.pdf", "https://www.osha.gov/sites/default/files/publications/osha3075.pdf"),
    ("osha", "osha3120-lockout-tagout.pdf", "https://www.osha.gov/sites/default/files/publications/osha3120.pdf"),
    ("osha", "osha-fs3529-lockout-tagout-factsheet.pdf", "https://www.osha.gov/sites/default/files/publications/OSHAFS3529.pdf"),
    # --- construction / fall / excavation / scaffold / ladders ---
    ("osha", "osha3912-fall-protection.pdf", "https://www.osha.gov/sites/default/files/publications/OSHA3912.pdf"),
    ("osha", "osha3080-excavations.pdf", "https://www.osha.gov/sites/default/files/publications/osha3080.pdf"),
    ("osha", "osha2226-trenching-excavation.pdf", "https://www.osha.gov/sites/default/files/publications/osha2226.pdf"),
    ("osha", "osha3150-scaffold-use-construction.pdf", "https://www.osha.gov/sites/default/files/publications/OSHA3150.pdf"),
    ("osha", "osha3124-stairways-ladders.pdf", "https://www.osha.gov/sites/default/files/publications/OSHA3124.pdf"),
    ("osha", "osha2202-construction-industry-digest.pdf", "https://www.osha.gov/sites/default/files/publications/osha2202.pdf"),
    ("osha", "osha3666-fall-prevention-training-guide.pdf", "https://www.osha.gov/sites/default/files/publications/osha3666.pdf"),
    ("osha", "osha3660-ladder-safety-quickcard.pdf", "https://www.osha.gov/sites/default/files/publications/osha3660.pdf"),
    ("osha", "osha3154-ppe-construction.pdf", "https://www.osha.gov/sites/default/files/publications/osha3154.pdf"),
    # --- confined space / materials / machine guarding ---
    ("osha", "osha3138-permit-required-confined-spaces.pdf", "https://www.osha.gov/sites/default/files/publications/OSHA3138.pdf"),
    ("osha", "osha2236-materials-handling-storage.pdf", "https://www.osha.gov/sites/default/files/publications/osha2236.pdf"),
    ("osha", "osha3170-safeguarding-equipment-amputations.pdf", "https://www.osha.gov/sites/default/files/publications/osha3170.pdf"),
    # --- chemical / hazcom / hearing / silica / PSM / bloodborne ---
    ("osha", "osha3695-hazard-communication-small-entity-guide.pdf", "https://www.osha.gov/sites/default/files/publications/osha3695.pdf"),
    ("osha", "osha3860-hazard-communication-quickcard.pdf", "https://www.osha.gov/sites/default/files/publications/osha3860.pdf"),
    ("osha", "osha3074-hearing-conservation.pdf", "https://www.osha.gov/sites/default/files/publications/osha3074.pdf"),
    ("osha", "osha3681-crystalline-silica.pdf", "https://www.osha.gov/sites/default/files/publications/OSHA3681.pdf"),
    ("osha", "osha3132-process-safety-management.pdf", "https://www.osha.gov/sites/default/files/publications/osha3132.pdf"),
    ("osha", "osha3186-bloodborne-pathogens.pdf", "https://www.osha.gov/sites/default/files/publications/osha3186.pdf"),
    ("osha", "osha3162-medical-screening-surveillance.pdf", "https://www.osha.gov/sites/default/files/publications/osha3162.pdf"),
    ("osha", "osha3156-cold-stress-quickcard.pdf", "https://www.osha.gov/sites/default/files/publications/osha3156.pdf"),
    # --- NIOSH (archive mirrors; live CDC often 403) ---
    (
        "niosh",
        "niosh-2005-149-pocket-guide-chemical-hazards.pdf",
        "https://www.cdc.gov/niosh/docs/2005-149/pdfs/2005-149.pdf",
    ),
    (
        "niosh",
        "niosh-2005-100-respirator-selection-logic.pdf",
        "https://web.archive.org/web/2020/https://www.cdc.gov/niosh/docs/2005-100/pdfs/2005-100.pdf",
    ),
    (
        "niosh",
        "niosh-87-113-confined-spaces.pdf",
        "https://web.archive.org/web/2020/https://www.cdc.gov/niosh/docs/87-113/pdfs/87-113.pdf",
    ),
    (
        "niosh",
        "niosh-2004-135-machine-safety.pdf",
        "https://web.archive.org/web/20240101000000if_/https://www.cdc.gov/niosh/docs/2004-135/pdfs/2004-135.pdf",
    ),
    (
        "niosh",
        "niosh-2016-161-portable-ladder-safety.pdf",
        "https://web.archive.org/web/2020/https://www.cdc.gov/niosh/docs/2016-161/pdfs/2016-161.pdf",
    ),
    (
        "niosh",
        "niosh-2001-113-excavation.pdf",
        "https://web.archive.org/web/2020/https://www.cdc.gov/niosh/docs/2001-113/pdfs/2001-113.pdf",
    ),
    (
        "niosh",
        "niosh-2000-116-preventing-falls.pdf",
        "https://web.archive.org/web/2020/https://www.cdc.gov/niosh/docs/2000-116/pdfs/2000-116.pdf",
    ),
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,*/*;q=0.8",
    "Referer": "https://www.osha.gov/",
}


def main() -> int:
    seen: set[str] = set()
    items = []
    for row in SEED:
        if row[1] in seen:
            continue
        seen.add(row[1])
        items.append(row)

    ok = 0
    failed: list[str] = []
    with httpx.Client(follow_redirects=True, timeout=120.0, headers=HEADERS) as client:
        for folder, name, url in items:
            dest = RAW / folder / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and dest.stat().st_size > 10_000:
                print(f"skip  {dest.relative_to(ROOT)} (exists)")
                ok += 1
                continue
            print(f"get   {name}")
            try:
                headers = dict(HEADERS)
                if "cdc.gov" in url or "archive.org" in url:
                    headers["Referer"] = "https://www.cdc.gov/"
                r = client.get(url, headers=headers)
                r.raise_for_status()
                if not r.content.startswith(b"%PDF"):
                    print(f"fail  {name}: not a PDF (type={r.headers.get('content-type')})")
                    failed.append(name)
                    continue
                dest.write_bytes(r.content)
                print(f"wrote {dest.relative_to(ROOT)} ({len(r.content):,} bytes)")
                ok += 1
            except Exception as exc:  # noqa: BLE001
                print(f"fail  {name}: {exc}")
                failed.append(name)

    pdfs = sorted((RAW / "osha").glob("*.pdf")) + sorted((RAW / "niosh").glob("*.pdf"))
    print(f"\n{ok}/{len(items)} listed docs available; {len(pdfs)} PDFs on disk")
    if failed:
        print("failed:")
        for name in failed:
            print(f"  - {name}")
    print("Next: uv run aleo-mill ingest --rebuild")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
