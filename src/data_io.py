"""Read simulation results and export figure data."""
from pathlib import Path
import json
import numpy as np


def read_point(path, job=None, keys=()):
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive['metadata_json']))
        if job is not None and metadata['job'] != job:
            raise ValueError(f'Checkpoint parameters differ from manifest: {path}')
        arrays = {key: archive[key].copy() for key in keys}
    for key, value in arrays.items():
        if value.dtype.kind in 'fc' and not np.all(np.isfinite(value)):
            raise ValueError(f'Nonfinite {key}: {path}')
    return arrays, metadata


def scan_points(run_dir, manifests=('scan.json',)):
    """Return unique (job, path) pairs from the scan manifests."""
    run_dir = Path(run_dir)
    points = {}
    for name in manifests:
        manifest = json.loads((run_dir/name).read_text())
        for job in manifest['jobs']:
            if 'model' in job:
                filename = f"{job['model']}_L{job['L']}_Jz{job['Jz']:.6f}.npz"
            else:
                filename = f"Jz{job['Jz']:.6f}.npz"
            path = run_dir/'points'/filename
            if path in points and points[path] != job:
                raise ValueError(f'Conflicting duplicate scan point: {path}')
            points[path] = job
    return [(job,path) for path,job in points.items()]


def grid_index(grid, value, name='grid value'):
    indices = np.flatnonzero(np.isclose(grid, value, rtol=0, atol=1e-10))
    if len(indices) != 1:
        raise ValueError(f'{name}={value:g} is not a unique saved sample; no interpolation is applied.')
    return int(indices[0])


def csv(path, header, *columns):
    values=np.column_stack(columns)
    if not np.all(np.isfinite(values)):
        raise ValueError(f'Nonfinite plot table: {path}')
    np.savetxt(path, values, delimiter=',', header=header, comments='', fmt='%.15g')
