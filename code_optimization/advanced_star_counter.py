import sys
import os
import math
import argparse
import tempfile
import numpy as np
import cv2
from mpi4py import MPI


# ---------------------------------------------------------------------------
# Distribution Utilities
# ---------------------------------------------------------------------------

def compute_distribution(total_rows, num_processes):
    """
    Compute per-process row counts and starting row indices.

    Handles the case where num_processes > total_rows by assigning zero rows
    to idle processes rather than crashing.

    Parameters
    ----------
    total_rows    : int  Total number of rows in the image.
    num_processes : int  Total number of MPI processes available.

    Returns
    -------
    row_counts    : list[int]  Number of rows assigned to each process.
    displacements : list[int]  Starting row index for each process.
    active_procs  : int        Number of processes that receive at least one row.
    """
    active_procs = min(total_rows, num_processes)
    base = total_rows // active_procs
    remainder = total_rows % active_procs

    row_counts = []
    for i in range(num_processes):
        if i < remainder:
            row_counts.append(base + 1)
        elif i < active_procs:
            row_counts.append(base)
        else:
            row_counts.append(0)  # Idle process

    displacements = [0]
    for i in range(1, num_processes):
        displacements.append(displacements[-1] + row_counts[i - 1])

    return row_counts, displacements, active_procs


def compute_overlap_bounds(rank, total_rows, row_counts, displacements, halo):
    """
    Compute the slice of rows each process should request including halo rows,
    and the interior slice to use for counting after thresholding.

    Parameters
    ----------
    rank         : int  This process's rank.
    total_rows   : int  Total image rows.
    row_counts   : list[int]
    displacements: list[int]
    halo         : int  Number of overlap rows on each side of the chunk.

    Returns
    -------
    fetch_start  : int  First row to fetch from the full image (clamped to 0).
    fetch_end    : int  One-past-last row to fetch (clamped to total_rows).
    core_start   : int  First row inside fetch_start that belongs to this process.
    core_end     : int  One-past-last core row.
    """
    core_start_abs = displacements[rank]
    core_end_abs = core_start_abs + row_counts[rank]

    fetch_start = max(0, core_start_abs - halo)
    fetch_end = min(total_rows, core_end_abs + halo)

    core_start = core_start_abs - fetch_start  # relative index inside fetched block
    core_end = core_end_abs - fetch_start

    return fetch_start, fetch_end, core_start, core_end


# ---------------------------------------------------------------------------
# Threshold Tuning
# ---------------------------------------------------------------------------

def compute_block_size(total_rows, total_cols):
    """
    Compute an adaptive threshold block size scaled to the image resolution.

    The block size is set to approximately 0.15% of the smaller image dimension,
    then rounded up to the nearest odd integer. This keeps the local neighborhood
    large enough to capture sky background gradients while small enough to isolate
    individual stellar point sources.

    Minimum block size is enforced at 11 (OpenCV minimum for adaptiveThreshold).
    """
    smaller_dim = min(total_rows, total_cols)
    raw = math.ceil(smaller_dim * 0.0015)
    if raw < 11:
        raw = 11
    if raw % 2 == 0:
        raw += 1
    return raw


# ---------------------------------------------------------------------------
# Image I/O
# ---------------------------------------------------------------------------

def read_image(image_path):
    """
    Decode the image once as 8-bit grayscale.

    OpenCV has no header-only read, so the shape comes from this same decode
    rather than from a second full read. Returns None when the file is missing
    or cannot be decoded.
    """
    return cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)


def to_memmap(image, tmp_dir=None):
    """
    Copy a decoded image into a read-only memory-mapped file and return
    (memmap, path).

    Once the caller drops its reference to the decoded array, the send loop
    pages rows in from disk as it slices them, so rank 0 holds one decoded copy
    only while loading, not for the whole distribution phase. The caller
    deletes the file at `path` when the sends are done.
    """
    fd, mmap_path = tempfile.mkstemp(prefix="astro_mmap_", suffix=".dat", dir=tmp_dir)
    os.close(fd)
    writable = np.memmap(mmap_path, dtype=np.uint8, mode="w+", shape=image.shape)
    writable[:] = image
    writable.flush()
    del writable
    return np.memmap(mmap_path, dtype=np.uint8, mode="r", shape=image.shape), mmap_path


# ---------------------------------------------------------------------------
# Counting
# ---------------------------------------------------------------------------

def count_bright_pixels(thresh, core_start, core_end):
    """Count pixels marked bright (255) in the core rows."""
    return np.int64(np.count_nonzero(thresh[core_start:core_end, :] == 255))


def count_stars(thresh, core_start, core_end, min_area=1):
    """
    Count connected bright regions (stars) whose centroid lies in the core rows.

    The block includes halo rows, so a star that straddles a chunk boundary is
    seen whole by both neighbours; owning it by its centroid row means exactly
    one of them counts it, as long as the halo is at least as tall as the
    largest star.
    """
    n, _, stats, centroids = cv2.connectedComponentsWithStats(thresh, connectivity=8)
    if n <= 1:
        return np.int64(0)
    areas = stats[1:, cv2.CC_STAT_AREA]
    rows = centroids[1:, 1]
    owned = (rows >= core_start) & (rows < core_end) & (areas >= min_area)
    return np.int64(np.count_nonzero(owned))


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    parser = argparse.ArgumentParser(
        description="Parallel astronomical star counter using MPI."
    )
    parser.add_argument(
        "image_path",
        type=str,
        help="Path to the input astronomical image (TIFF, PNG, FITS-exported, etc.)"
    )
    parser.add_argument(
        "--halo", type=int, default=30,
        help="Number of overlap rows on each chunk boundary (default: 30)."
    )
    parser.add_argument(
        "--threshold-constant", type=int, default=None,
        help="Constant subtracted from the local mean in the adaptive threshold. "
             "Default: 0 for --count pixels, -20 for --count stars (a star must be "
             "20 levels brighter than its surroundings)."
    )
    parser.add_argument(
        "--count", choices=("pixels", "stars"), default="pixels",
        help="What to count: bright pixels (default, as in the earlier phases) or "
             "connected bright regions, one per star."
    )
    parser.add_argument(
        "--min-area", type=int, default=1,
        help="With --count stars, ignore regions smaller than this many pixels (default: 1)."
    )
    parser.add_argument(
        "--tmp-dir", default=None,
        help="Folder for the temporary memory-mapped copy of the image (default: system temp)."
    )
    args = parser.parse_args()
    image_path = args.image_path
    halo = max(0, args.halo)
    count_mode = args.count
    C_constant = args.threshold_constant
    if C_constant is None:
        C_constant = -20 if count_mode == "stars" else 0

    # Rank 0 decodes the image once. A shape of (0, 0) tells every rank that it
    # could not be read, so they all stop instead of waiting forever for data.
    shape_buf = np.zeros(2, dtype=np.int64)
    image = None

    if rank == 0:
        t_io_start = MPI.Wtime()
        image = read_image(image_path)
        t_io_end = MPI.Wtime()
        if image is None:
            print(f"[Rank 0] Cannot open image: {image_path}", file=sys.stderr)
        else:
            shape_buf[:] = image.shape
            print(f"[Rank 0] Image dimensions: {image.shape[0]} rows x {image.shape[1]} cols")
            print(f"[Rank 0] Image read time: {t_io_end - t_io_start:.4f} sec")

    comm.Bcast(shape_buf, root=0)
    total_rows = int(shape_buf[0])
    total_cols = int(shape_buf[1])
    if total_rows == 0 or total_cols == 0:
        sys.exit(1)

    row_counts, displacements, active_procs = compute_distribution(total_rows, size)

    if active_procs < size and rank == 0:
        print(
            f"[Warning] {size} processes launched but image has only {total_rows} rows. "
            f"{size - active_procs} process(es) will be idle."
        )

    block_size = compute_block_size(total_rows, total_cols)
    # The halo must cover half the threshold window, or rows near a chunk edge
    # are thresholded against a different neighbourhood than in a single pass.
    min_halo = block_size // 2
    if halo < min_halo:
        if rank == 0:
            print(f"[Rank 0] Raising halo from {halo} to {min_halo} rows to cover "
                  f"the {block_size}-pixel threshold window.")
        halo = min_halo

    my_row_count = row_counts[rank]
    is_idle = (my_row_count == 0)

    if not is_idle:
        fetch_start, fetch_end, core_start, core_end = compute_overlap_bounds(
            rank, total_rows, row_counts, displacements, halo
        )
        fetch_rows = fetch_end - fetch_start
    else:
        fetch_rows = 0
        core_start = 0
        core_end = 0

    if rank == 0:
        print(f"[Rank 0] Computed adaptive threshold block size: {block_size}")

    w_start = MPI.Wtime()

    if rank == 0:
        t_load_start = MPI.Wtime()
        full_image, mmap_path = to_memmap(image, args.tmp_dir)
        del image  # from here rows are paged in from the mapped file
        t_load_end = MPI.Wtime()
        print(f"[Rank 0] Memory-mapped image load time: {t_load_end - t_load_start:.4f} sec")

        try:
            for dest in range(1, size):
                if row_counts[dest] == 0:
                    continue
                d_fetch_start, d_fetch_end, _, _ = compute_overlap_bounds(
                    dest, total_rows, row_counts, displacements, halo
                )
                chunk = np.ascontiguousarray(
                    full_image[d_fetch_start:d_fetch_end, :], dtype=np.uint8
                )
                comm.Send(chunk, dest=dest, tag=dest)

            if not is_idle:
                local_chunk = np.ascontiguousarray(
                    full_image[fetch_start:fetch_end, :], dtype=np.uint8
                )
            else:
                local_chunk = None
        finally:
            del full_image
            os.remove(mmap_path)

    else:
        if not is_idle:
            local_chunk = np.empty((fetch_rows, total_cols), dtype=np.uint8)
            comm.Recv(local_chunk, source=0, tag=rank)
        else:
            local_chunk = None

    t_compute_start = MPI.Wtime()

    local_star_count = np.int64(0)

    if not is_idle:
        local_thresh = cv2.adaptiveThreshold(
            local_chunk,
            maxValue=255,
            adaptiveMethod=cv2.ADAPTIVE_THRESH_MEAN_C,
            thresholdType=cv2.THRESH_BINARY,
            blockSize=block_size,
            C=C_constant
        )

        if count_mode == "stars":
            local_star_count = count_stars(local_thresh, core_start, core_end, args.min_area)
        else:
            local_star_count = count_bright_pixels(local_thresh, core_start, core_end)

    t_compute_end = MPI.Wtime()
    compute_time = t_compute_end - t_compute_start

    print(f"[Rank {rank}] Local {count_mode} count: {local_star_count} "
          f"| Compute time: {compute_time:.4f} sec")

    total_star_count = comm.allreduce(local_star_count, op=MPI.SUM)

    all_compute_times = comm.gather(compute_time, root=0)

    if rank == 0:
        w_end = MPI.Wtime()
        total_wall_time = w_end - w_start

        min_t = min(all_compute_times)
        max_t = max(all_compute_times)
        avg_t = sum(all_compute_times) / len(all_compute_times)
        imbalance_pct = ((max_t - min_t) / max_t * 100) if max_t > 0 else 0.0

        print()
        print("=" * 60)
        print(f"  Image           : {image_path}")
        print(f"  Dimensions      : {total_rows} x {total_cols}")
        print(f"  MPI processes   : {size} ({active_procs} active)")
        print(f"  Block size used : {block_size}")
        print(f"  Halo rows       : {halo}")
        label = "Total stars" if count_mode == "stars" else "Bright pixels"
        print(f"  {label:<16}: {total_star_count}")
        print(f"  Threshold C     : {C_constant}")
        print(f"  Wall time       : {total_wall_time:.4f} sec")
        print(f"  Compute times   : min={min_t:.4f}s  max={max_t:.4f}s  avg={avg_t:.4f}s")
        print(f"  Load imbalance  : {imbalance_pct:.1f}%")
        print("=" * 60)


if __name__ == "__main__":
    main()
