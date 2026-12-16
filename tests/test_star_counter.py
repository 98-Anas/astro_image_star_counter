import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest

from advanced_star_counter import (
    compute_block_size,
    compute_distribution,
    compute_overlap_bounds,
    count_bright_pixels,
    count_stars,
)


def test_distribution_covers_every_row_once():
    counts, displacements, active = compute_distribution(10, 3)
    assert counts == [4, 3, 3]
    assert displacements == [0, 4, 7]
    assert active == 3


def test_more_processes_than_rows_leaves_idle_ranks():
    counts, _, active = compute_distribution(2, 4)
    assert counts == [1, 1, 0, 0]
    assert active == 2


def test_overlap_bounds_clamp_at_the_image_edges():
    counts, displacements, _ = compute_distribution(100, 4)
    assert compute_overlap_bounds(0, 100, counts, displacements, 5) == (0, 30, 0, 25)
    assert compute_overlap_bounds(3, 100, counts, displacements, 5) == (70, 100, 5, 30)


def test_block_size_is_odd_and_at_least_11():
    assert compute_block_size(100, 100) == 11
    size = compute_block_size(12788, 40000)
    assert size % 2 == 1 and size >= 11


def _mpirun(*args, **kwargs):
    # Importing the counter starts MPI in this test process; its OMPI_/PMIX_
    # variables would make a nested mpirun refuse to start, so drop them.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OMPI_", "PMIX_"))}
    cmd = ["mpirun", "--allow-run-as-root", "--oversubscribe", *args]
    return subprocess.run(cmd, env=env, capture_output=True, text=True, **kwargs)


def _star_image(rows, cols, centres):
    img = np.full((rows, cols), 10, np.uint8)
    for y, x in centres:
        cv2.circle(img, (x, y), 2, 255, -1)
    return img


def test_a_star_on_a_chunk_boundary_is_counted_once():
    # Rows 0-49 belong to the first process and 50-99 to the second; the star
    # straddles row 50 and each process sees it whole thanks to the halo.
    img = _star_image(100, 60, [(50, 30), (10, 10), (90, 50)])
    _, thresh = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY)
    first = count_stars(thresh[0:60], 0, 50)
    second = count_stars(thresh[40:100], 10, 60)
    assert first + second == 3


def test_bright_pixels_only_count_core_rows():
    thresh = np.zeros((10, 4), np.uint8)
    thresh[0:3] = 255
    assert count_bright_pixels(thresh, 2, 10) == 4


@pytest.mark.skipif(shutil.which("mpirun") is None, reason="needs Open MPI")
@pytest.mark.parametrize("procs", [1, 3])
def test_mpi_run_finds_every_star(tmp_path, procs):
    rng = np.random.default_rng(7)
    centres = [(int(y), int(x)) for y, x in zip(range(20, 600, 29), rng.integers(10, 790, 20))]
    path = tmp_path / "field.png"
    cv2.imwrite(str(path), _star_image(620, 800, centres))
    out = _mpirun("-n", str(procs), sys.executable, "code_optimization/advanced_star_counter.py",
                  str(path), "--count", "stars", "--tmp-dir", str(tmp_path),
                  timeout=120, check=True).stdout
    assert "Total stars     : 20" in out
    assert list(tmp_path.iterdir()) == [path]  # the memory-mapped copy is removed


@pytest.mark.skipif(shutil.which("mpirun") is None, reason="needs Open MPI")
def test_mpi_run_stops_on_a_missing_image(tmp_path):
    result = _mpirun("-n", "2", sys.executable, "code_optimization/advanced_star_counter.py",
                     str(tmp_path / "missing.png"), timeout=60)
    assert result.returncode != 0
    assert "Cannot open image" in result.stderr
