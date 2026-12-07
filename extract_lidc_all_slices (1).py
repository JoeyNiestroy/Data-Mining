#!/usr/bin/env python3
"""Extract ONE 64x64 patch for EACH annotated axial slice of EACH clustered LIDC nodule.

Reuse the DICOM header index and patient splits produced by extract_lidc_nodules_fixed.py.
No CT volume is loaded; individual DICOM slices are decoded as needed.

Outputs have the same two filenames/format expected by train_lidc_vae_large.py:
    nodule_images.npy: (N_slices,1,64,64) float32 in [0,1]
    nodule_metadata.csv: one row per patch, with patient/nodule/slice identifiers.

All patches belonging to a patient retain its OLD split to prevent leakage.
"""
import argparse
import csv
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# Legacy pylidc compatibility with NumPy >= 1.24
if 'int' not in np.__dict__:
    np.int = int

LOG = logging.getLogger('lidc_all_slices')
RATINGS = ('texture', 'margin', 'spiculation', 'malignancy', 'subtlety',
           'internalStructure', 'calcification', 'sphericity', 'lobulation')


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('/sfs/weka/scratch/nyr5zq/data_mining/lidc_processed'),
                   help='Existing one-slice dataset with patient_splits.csv')
    p.add_argument('--output', type=Path, default=Path('/sfs/weka/scratch/nyr5zq/data_mining/lidc_all_slices'))
    p.add_argument('--dicom-index', type=Path,
                   default=Path('/sfs/weka/scratch/nyr5zq/data_mining/lidc_test/dicom_index.csv'))
    p.add_argument('--patch-size', type=int, default=64)
    p.add_argument('--window-low', type=float, default=-1000.0)
    p.add_argument('--window-high', type=float, default=400.0)
    p.add_argument('--max-scans', type=int, default=None)
    p.add_argument('--max-z-error-mm', type=float, default=2.0)
    p.add_argument('--min-readers', type=int, default=1)
    p.add_argument('--save-preview', action='store_true')
    return p.parse_args()


def load_index(filename):
    by_series = defaultdict(list)
    with filename.open(newline='') as f:
        for r in csv.DictReader(f):
            by_series[r['series_uid']].append((float(r['z']), r['sop_uid'], Path(r['path'])))
    for v in by_series.values():
        v.sort(key=lambda x: x[0])
    return by_series


def get_patient_splits(folder):
    splits = {}
    with (folder / 'patient_splits.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            splits[r['patient_id']] = r['split']
    return splits


def median_rating(anns, key):
    values = []
    for a in anns:
        try:
            v = float(getattr(a, key))
            if np.isfinite(v) and 1 <= v <= 5:
                values.append(v)
        except (TypeError, ValueError, AttributeError):
            pass
    return float(np.median(values)) if values else ''


def crop(image, row, col, size, pad):
    row0, col0 = int(round(row)) - size // 2, int(round(col)) - size // 2
    h, w = image.shape
    r0, r1 = max(0, row0), min(h, row0 + size)
    c0, c1 = max(0, col0), min(w, col0 + size)
    if r1 <= r0 or c1 <= c0:
        raise ValueError('crop_outside_image')
    out = np.full((size, size), pad, dtype=np.float32)
    out[r0-row0:r1-row0, c0-col0:c1-col0] = image[r0:r1, c0:c1]
    return out


def candidate_slices(anns, entries, tolerance):
    """Deduplicate reader contours to ONE patch per physical CT slice.

    For each actual contour, use its 2D polygon coordinates to locate that
    nodule ON THAT SLICE (rather than relying on a volume-wide centroid).
    """
    per_sop = defaultdict(list)
    for ann in anns:
        for con in ann.contours:
            try:
                z = float(con.image_z_position)
                z_dicom, sop, path = min(entries, key=lambda e: abs(e[0] - z))
                if abs(z_dicom-z) > tolerance:
                    continue
                coords = np.asarray(con.to_matrix(include_k=False), dtype=float)
                if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < 3:
                    continue
                if not np.isfinite(coords).all():
                    continue
                # Row/col center from contour's polygon bounding box
                center = (coords.min(axis=0) + coords.max(axis=0)) / 2
                per_sop[sop].append((center, coords, z_dicom, path, abs(z_dicom-z)))
            except (TypeError, ValueError, AttributeError):
                continue
    result = []
    for sop, polygons in per_sop.items():
        center = np.median(np.stack([x[0] for x in polygons]), axis=0)
        all_points = np.concatenate([x[1] for x in polygons], axis=0)
        rmin, cmin = all_points.min(axis=0)
        rmax, cmax = all_points.max(axis=0)
        z, path = polygons[0][2], polygons[0][3]
        result.append((z, sop, path, center, (rmin,cmin,rmax,cmax),
                       len(polygons), max(x[4] for x in polygons)))
    result.sort(key=lambda x: x[0])
    return result


def save_csv(path, rows):
    if not rows:
        path.write_text('')
        return
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def main():
    import pydicom
    import pylidc as pl

    a = args_parser()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if a.patch_size < 8 or a.window_high <= a.window_low:
        raise ValueError('Invalid patch size or HU window')
    a.output.mkdir(parents=True, exist_ok=True)
    by_series = load_index(a.dicom_index)
    splits = get_patient_splits(a.data)
    scans = pl.query(pl.Scan).order_by(pl.Scan.patient_id, pl.Scan.series_instance_uid).all()
    if a.max_scans is not None:
        scans = scans[:a.max_scans]
    LOG.info('Loaded %s DICOM series and %s patient splits', len(by_series), len(splits))
    imgs, rows, errors = [], [], []
    # Reuse a pixel array only across nodules sharing a CT slice.
    # Clear cache between scans so memory does not grow across 1,018 scans.
    for scan_idx, scan in enumerate(scans, 1):
        uid, pid = str(scan.series_instance_uid), str(scan.patient_id)
        entries = by_series.get(uid, [])
        if not entries:
            errors.append(dict(patient_id=pid, series_uid=uid, group_index='', reason='series_missing'))
            continue
        if pid not in splits:
            errors.append(dict(patient_id=pid, series_uid=uid, group_index='', reason='patient_not_in_existing_splits'))
            continue
        try:
            groups = scan.cluster_annotations()
        except Exception as exc:
            errors.append(dict(patient_id=pid, series_uid=uid, group_index='', reason='cluster: '+str(exc)[:160]))
            continue
        pixels_by_sop = {}
        for gi, anns in enumerate(groups):
            if len(anns) < a.min_readers:
                continue
            candidates = candidate_slices(anns, entries, a.max_z_error_mm)
            ratings = {k: median_rating(anns, k) for k in RATINGS}
            nodule_key = f'{uid}__{gi}'
            for j, (z, sop, path, center, bounds, n_contours, zerr) in enumerate(candidates):
                try:
                    if sop not in pixels_by_sop:
                        ds = pydicom.dcmread(str(path))
                        raw = ds.pixel_array.astype(np.float32)
                        if raw.ndim != 2:
                            raise ValueError('not_2d')
                        pixels_by_sop[sop] = (raw * float(getattr(ds,'RescaleSlope',1))
                                              + float(getattr(ds,'RescaleIntercept',0)), ds)
                    hu, ds = pixels_by_sop[sop]
                    patch = crop(hu, center[0], center[1], a.patch_size, a.window_low)
                    patch = ((np.clip(patch, a.window_low, a.window_high) - a.window_low)
                             / (a.window_high - a.window_low)).astype(np.float32)
                    row0 = int(round(center[0])) - a.patch_size // 2
                    col0 = int(round(center[1])) - a.patch_size // 2
                    rmin, cmin, rmax, cmax = bounds
                    boundary_clipped = (rmin < row0 or cmin < col0 or
                                        rmax >= row0+a.patch_size or cmax >= col0+a.patch_size)
                    row = dict(image_index=len(imgs), patient_id=pid, split=splits[pid],
                               series_uid=uid, group_index=gi, nodule_id=nodule_key,
                               slice_index_in_nodule=j, sop_uid=sop, z_mm=z,
                               center_row=float(center[0]), center_col=float(center[1]),
                               contour_count=n_contours, n_readers=len(anns),
                               boundary_clipped=int(boundary_clipped),
                               bbox_height_px=float(rmax-rmin), bbox_width_px=float(cmax-cmin),
                               max_z_error_mm=zerr,
                               pixel_spacing_row_mm=float(ds.PixelSpacing[0]) if hasattr(ds,'PixelSpacing') else '',
                               pixel_spacing_col_mm=float(ds.PixelSpacing[1]) if hasattr(ds,'PixelSpacing') else '',
                               dicom_path=str(path), **ratings)
                    imgs.append(patch[None])
                    rows.append(row)
                except Exception as exc:
                    errors.append(dict(patient_id=pid, series_uid=uid,
                                       group_index=gi, sop_uid=sop,
                                       reason=type(exc).__name__+': '+str(exc)[:160]))
        if scan_idx % 50 == 0 or (a.max_scans and scan_idx == len(scans)):
            LOG.info('%d/%d scans | patches=%d | nodules=%d | errors=%d',
                     scan_idx, len(scans), len(imgs), len(set(r['nodule_id'] for r in rows)), len(errors))

    save_csv(a.output/'failures.csv', errors)
    if not imgs:
        raise SystemExit('No patches extracted; see failures.csv')
    X = np.stack(imgs).astype(np.float32)
    meta = rows
    np.save(a.output/'nodule_images.npy', X)
    save_csv(a.output/'nodule_metadata.csv', meta)
    save_csv(a.output/'patient_splits.csv',
             [dict(patient_id=k, split=v) for k,v in sorted(splits.items())])
    nodule_counts = Counter(r['nodule_id'] for r in meta)
    report = dict(images_shape=list(X.shape), patches=len(X), unique_nodules=len(nodule_counts),
                  patients=len(set(r['patient_id'] for r in meta)),
                  slices_per_nodule=dict(min=min(nodule_counts.values()),
                                         median=float(np.median(list(nodule_counts.values()))),
                                         max=max(nodule_counts.values())),
                  patch_splits=dict(Counter(r['split'] for r in meta)),
                  patient_splits=dict(Counter(r['split'] for r in {r['patient_id']:r for r in meta}.values())),
                  clipped_contour_patches=sum(r['boundary_clipped'] for r in meta),
                  errors=len(errors),
                  note='One patch per annotated DICOM slice per pylidc nodule; NOT independent observations. Patient split reused from original. Native pixel spacing.')
    (a.output/'preprocessing_summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    if a.save_preview:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X), size=min(24,len(X)), replace=False)
        fig,axes=plt.subplots(4,6,figsize=(12,8))
        for ax in axes.flat:
            ax.axis('off')
        for ax,i in zip(axes.flat,idx):
            ax.imshow(X[i,0],cmap='gray',vmin=0,vmax=1)
            ax.set_title(f"{meta[i]['patient_id']} / z={meta[i]['z_mm']:.1f}",fontsize=7)
        fig.tight_layout()
        fig.savefig(a.output/'slice_contact_sheet.png',dpi=160)
        plt.close(fig)

if __name__ == '__main__':
    main()
