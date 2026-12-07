#!/usr/bin/env python3
"""Download series listed in a TCIA .tcia manifest via public NBIA REST API."""
import argparse
import concurrent.futures
import io
import re
import time
import zipfile
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = 'https://services.cancerimagingarchive.net/nbia-api/services/v1/getImage'
UID = re.compile(r'^\d+(?:\.\d+)+$')

def series_from_manifest(path):
    lines = Path(path).read_text(encoding='utf-8-sig').splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == 'ListOfSeriesToDownload=') + 1
    except StopIteration:
        raise ValueError('Manifest missing ListOfSeriesToDownload=')
    return list(dict.fromkeys(line.strip() for line in lines[start:] if UID.fullmatch(line.strip())))

def download(uid, root, attempts):
    dest = root / uid
    marker = dest / '.complete'
    if marker.exists():
        return uid, 'skipped'
    dest.mkdir(parents=True, exist_ok=True)
    url = API + '?' + urlencode({'SeriesInstanceUID': uid})
    for attempt in range(attempts):
        temp = root / (uid + '.zip.part')
        try:
            req = Request(url, headers={'User-Agent': 'LIDC-research-downloader/1.0'})
            with urlopen(req, timeout=240) as response, temp.open('wb') as out:
                import shutil
                shutil.copyfileobj(response, out, length=1024*1024)
            with zipfile.ZipFile(temp) as archive:
                bad = archive.testzip()
                if bad:
                    raise ValueError(f'Corrupt ZIP entry: {bad}')
                for member in archive.infolist():
                    target = (dest / member.filename).resolve()
                    if not target.is_relative_to(dest.resolve()):
                        raise ValueError('Unsafe ZIP path')
                archive.extractall(dest)
            marker.write_text('complete\n')
            temp.unlink(missing_ok=True)
            return uid, 'downloaded'
        except Exception as exc:
            temp.unlink(missing_ok=True)
            if attempt == attempts - 1:
                return uid, f'FAILED: {exc}'
            time.sleep(min(30, 2 ** attempt * 3))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('manifest', type=Path)
    p.add_argument('--output', type=Path, default=Path('LIDC-IDRI'))
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--limit', type=int, default=None, help='For a small pilot download')
    p.add_argument('--retries', type=int, default=4)
    args = p.parse_args()
    uids = series_from_manifest(args.manifest)
    if args.limit is not None:
        uids = uids[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    print(f'Downloading {len(uids)} series to {args.output}', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (uid, status) in enumerate(pool.map(lambda u: download(u, args.output, args.retries), uids), 1):
            print(f'[{i}/{len(uids)}] {uid}: {status}', flush=True)
