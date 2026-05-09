"""Create windows corresponding to a list of longitude/latitude."""

import argparse
import json
from datetime import UTC, datetime

from upath import UPath

from .util import create_windows_with_highres_time, create_windows_from_local

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create windows based on specified locations",
    )
    parser.add_argument(
        "--ds_path",
        type=str,
        help="Dataset path",
        required=True,
    )
    parser.add_argument(
        "--fname",
        type=str,
        help="JSON filename containing list of [lon, lat]",
        required=True,
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="Number of worker processes",
        default=32,
    )
    parser.add_argument(
        "--from_local",
        action="store_true",
        help="Use local-file-based window creation",
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=None,
        help="Required when --from_local is set",
    )
    parser.add_argument(
        "--local_layers",
        type=str,
        default=None,
        help="Comma-separated LocalFiles layer names. Default: use all LocalFiles layers in config",
    )
    parser.add_argument(
        "--skip_time_check",
        action="store_true",
        help="Skip querying local data sources for timestamps; create windows for all tiles",
    )
    parser.add_argument(
        "--default_time",
        type=str,
        default=None,
        help="Timestamp to use when --skip_time_check is set (format: YYYY-MM-DD). "
             "Defaults to midpoint of START_TIME..END_TIME.",
    )
    args = parser.parse_args()

    with open(args.fname) as f:
        lonlats = [(lon, lat) for lon, lat in json.load(f)]

    ds_path = UPath(args.ds_path)

    if args.from_local:
        if args.resolution is None:
            raise ValueError("--resolution is required when --from_local is set")

        local_layer_names = None
        if args.local_layers:
            local_layer_names = [x.strip() for x in args.local_layers.split(",") if x.strip()]

        default_time = None
        if args.default_time:
            default_time = datetime.strptime(args.default_time, "%Y-%m-%d").replace(tzinfo=UTC)

        create_windows_from_local(
            ds_path=ds_path,
            lonlats=lonlats,
            resolution=args.resolution,
            workers=args.workers,
            local_layer_names=local_layer_names,
            skip_time_check=args.skip_time_check,
            default_time=default_time,
        )
    else:
        create_windows_with_highres_time(
            ds_path,
            lonlats,
            force_lowres_prob=0.25,
            workers=args.workers,
        )