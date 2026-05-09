"""Post-process ingested NAIP data into the OlmoEarth Pretrain dataset."""

import argparse
import csv
import multiprocessing

import tqdm
from rslearn.data_sources import Item
from rslearn.dataset import Dataset, Window
from rslearn.utils.mp import star_imap_unordered
from rslearn.utils.raster_format import GeotiffRasterFormat
from upath import UPath

from olmoearth_pretrain.data.constants import Modality, TimeSpan
from olmoearth_pretrain.dataset.utils import get_modality_fname

from ..constants import METADATA_COLUMNS
from ..util import get_modality_temp_meta_fname, get_window_metadata
from .multitemporal_raster import get_adjusted_projection_and_bounds
from datetime import UTC, datetime

# Layer name in the input rslearn dataset.
LAYER_NAME = "change_survey_2_5_10"


def convert_change_survey_2_5_10(window: Window, olmoearth_path: UPath) -> None:
    """Add CHANGE_SURVEY_2_5_10 data for this window to the OlmoEarth Pretrain dataset.

    This is for CHANGE_SURVEY_2_5_10 data at 1024 x 1024 under 2.5 m/pixel tiling.

    Args:
        window: the rslearn window to read data from.
        olmoearth_path: OlmoEarth Pretrain dataset path to write to.
    """
    window_metadata = get_window_metadata(window)
    layer_datas = window.load_layer_datas()
    raster_format = GeotiffRasterFormat()

    # CHANGE_SURVEY_2_5_10 is just one mosaic.
    item_groups = layer_datas[LAYER_NAME].serialized_item_groups
    if len(item_groups) == 0:
        return
    # item_group = item_groups[0]

    # 直接指定时间
    start_time = datetime(2025,1,1,tzinfo=UTC)
    end_time = datetime(2025,12,31, tzinfo=UTC)
    # for item_data in item_group:
    #     item = Item.deserialize(item_data)
    #     if start_time is None or item.geometry.time_range[0] < start_time:
    #         start_time = item.geometry.time_range[0]
    #     if end_time is None or item.geometry.time_range[1] > end_time:
    #         end_time = item.geometry.time_range[1]

    # Assert for type checking: we already checked that len(item_groups) > 0 so the
    # times should never be None.
    assert start_time is not None and end_time is not None  # nosec

    assert len(Modality.CHANGE_SURVEY_2_5_10.band_sets) == 1
    band_set = Modality.CHANGE_SURVEY_2_5_10.band_sets[0]
    # Adjust the projection/bounds for the band set's resolution.
    # This is because we use 10 m/pixel tile but the data is still at 0.625 m/pixel.
    adjusted_projection, adjusted_bounds = get_adjusted_projection_and_bounds(
        Modality.CHANGE_SURVEY_2_5_10, band_set, window.projection, window.bounds
    )
    raster_dir = window.get_raster_dir(LAYER_NAME, band_set.bands)
    image = raster_format.decode_raster(
        raster_dir, adjusted_projection, adjusted_bounds
    )
    dst_fname = get_modality_fname(
        olmoearth_path,
        Modality.CHANGE_SURVEY_2_5_10,
        TimeSpan.STATIC,
        window_metadata,
        band_set.get_resolution(),
        "tif",
    )
    raster_format.encode_raster(
        path=dst_fname.parent,
        projection=adjusted_projection,
        bounds=adjusted_bounds,
        array=image,
        fname=dst_fname.name,
    )
    metadata_fname = get_modality_temp_meta_fname(
        olmoearth_path, Modality.CHANGE_SURVEY_2_5_10, TimeSpan.STATIC, window.name
    )
    metadata_fname.parent.mkdir(parents=True, exist_ok=True)
    with metadata_fname.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_COLUMNS)
        writer.writeheader()
        writer.writerow(
            dict(
                crs=window_metadata.crs,
                col=window_metadata.col,
                row=window_metadata.row,
                tile_time=window_metadata.time.isoformat(),
                image_idx="0",
                start_time=start_time.isoformat(),
                end_time=end_time.isoformat(),
            )
        )


if __name__ == "__main__":
    multiprocessing.set_start_method("forkserver")

    parser = argparse.ArgumentParser(
        description="Post-process OlmoEarth Pretrain data",
    )
    parser.add_argument(
        "--ds_path",
        type=str,
        help="Source rslearn dataset path",
        required=True,
    )
    parser.add_argument(
        "--olmoearth_path",
        type=str,
        help="Destination OlmoEarth Pretrain dataset path",
        required=True,
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="Number of workers to use",
        default=32,
    )
    args = parser.parse_args()

    dataset = Dataset(UPath(args.ds_path))
    olmoearth_path = UPath(args.olmoearth_path)

    jobs = []
    for window in dataset.load_windows(
        workers=args.workers, show_progress=True, groups=["res_10"]
    ):
        jobs.append(
            dict(
                window=window,
                olmoearth_path=olmoearth_path,
            )
        )

    p = multiprocessing.Pool(args.workers)
    outputs = star_imap_unordered(p, convert_change_survey_2_5_10, jobs)
    for _ in tqdm.tqdm(outputs, total=len(jobs)):
        pass
    p.close()
