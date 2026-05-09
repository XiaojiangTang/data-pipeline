import argparse
import json
import math
import multiprocessing
from multiprocessing.pool import IMapIterator
import random
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import geopandas as gpd
import shapely
import tqdm
from pyproj import CRS, Transformer
from shapely.geometry import Polygon, Point, box
from shapely.ops import unary_union
from shapely.prepared import prep
from datetime import UTC
try:
    from upath import UPath
except ImportError:
    from pathlib import Path as UPath  # fallback

# ---- rslearn imports: different versions may expose these in different places ----
try:
    from rslearn import Dataset
except ImportError:
    from rslearn.dataset import Dataset

try:
    from rslearn.dataset.window import Window
except ImportError:
    from rslearn.dataset import Window

from rslearn.utils.geometry import Projection

# =========================
# Config / constants
# =========================
HIGH_RESOLUTION = 10
WINDOW_SIZE = 256
WINDOW_DURATION = timedelta(days=14)  # 2025-07-22 to 2025-08-05

# Fixed center: midpoint of 2025-07-22 ~ 2025-08-05
WINDOW_CENTER_TIME = datetime(2025, 7, 29, 7, 49, 55, tzinfo=UTC)


# =========================
# Data classes
# =========================
@dataclass(frozen=True)
class Tile:
    """A tile (grid cell) with a specific CRS, resolution, column, and row."""
    crs: CRS
    resolution: float
    col: int
    row: int

    def to_resolution(self, resolution: float) -> "Tile":
        """
        Get the corresponding tile at a coarser resolution.

        NOTE:
        当前这个脚本只生成 0.3，因此这个函数主要是为了保持和原结构一致。
        """
        if resolution < self.resolution:
            raise ValueError(
                f"target resolution {resolution} is not coarser than {self.resolution}"
            )
        ratio = resolution / self.resolution
        factor = round(ratio)
        if not math.isclose(ratio, factor, rel_tol=0, abs_tol=1e-9):
            raise ValueError(
                f"resolution {resolution} is not an integer multiple of {self.resolution}"
            )
        return Tile(
            crs=self.crs,
            resolution=resolution,
            col=self.col // factor,
            row=self.row // factor,
        )


@dataclass(frozen=True)
class WindowMetadata:
    """Metadata used to define one rslearn window."""
    crs: str
    resolution: float
    col: int
    row: int
    time: datetime

    def get_window_name(self) -> str:
        return f"{self.crs}_{self.resolution}_{self.col}_{self.row}"


# =========================
# Small utilities
# =========================
def sample_timestamp(start_time: datetime, end_time: datetime) -> datetime:
    """Sample one timestamp uniformly from [start_time, end_time]."""
    if end_time <= start_time:
        raise ValueError("END_TIME must be later than START_TIME")
    delta_seconds = (end_time - start_time).total_seconds()
    offset = random.random() * delta_seconds
    return start_time + timedelta(seconds=offset)


class StarImapUnorderedWrapper:
    """Wrapper that expands kwargs dict when calling fn(**kwargs)."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        self.fn = fn

    def __call__(self, kwargs: dict[str, Any]) -> Any:
        return self.fn(**kwargs)


def star_imap(
    p: multiprocessing.pool.Pool,
    fn: Callable[..., Any],
    kwargs_list: list[dict[str, Any]],
):
    """Wrapper for Pool.imap that exposes kwargs to the function."""
    return p.imap(StarImapUnorderedWrapper(fn), kwargs_list)


def ensure_dataset_initialized(ds_path: UPath) -> None:
    """
    Ensure ds_path exists and contains a minimal config.json.

    这里只是为了让 Dataset(ds_path) 能正常初始化 storage。
    真正 prepare/materialize 某些 layer 时，你还需要把 config.json
    换成你项目里对应的数据源配置。
    """
    ds_path = UPath(ds_path)
    ds_path.mkdir(parents=True, exist_ok=True)

    config_path = ds_path / "config.json"
    if not config_path.exists():
        print(f"[INFO] {config_path} not found, creating a minimal config.json")
        with config_path.open("w", encoding="utf-8") as f:
            json.dump({"layers": {}}, f, indent=2, ensure_ascii=False)


# =========================
# Boundary loading
# =========================
def _read_text_with_fallback(path: str) -> str:
    raw = Path(path).read_bytes()
    for enc in ["utf-8-sig", "utf-8", "gb18030", "gbk", "gb2312", "latin1"]:
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def read_kml_boundary(path: str) -> gpd.GeoDataFrame:
    """
    Read KML boundary manually.

    这样做是为了绕过某些 KML + pyogrio/GDAL 的编码兼容问题，
    特别是你前面遇到的 gb2312 场景。
    """
    text = _read_text_with_fallback(path)

    # 去掉 XML 声明，避免 "unknown encoding"
    text = re.sub(r"^\s*<\?xml[^>]*\?>", "", text, count=1, flags=re.IGNORECASE)

    root = ET.fromstring(text)

    ns = {"kml": "http://www.opengis.net/kml/2.2"}
    polygons = []

    # 先取 outerBoundary
    coord_nodes = root.findall(
        ".//kml:Polygon/kml:outerBoundaryIs/kml:LinearRing/kml:coordinates",
        ns,
    )

    # 有些 KML 可能没有 namespace，再兜底找一次
    if not coord_nodes:
        coord_nodes = root.findall(".//Polygon/outerBoundaryIs/LinearRing/coordinates")

    for node in coord_nodes:
        if node.text is None:
            continue

        coord_text = node.text.strip()
        if not coord_text:
            continue

        coords = []
        for item in coord_text.split():
            parts = item.split(",")
            if len(parts) < 2:
                continue
            lon = float(parts[0])
            lat = float(parts[1])
            coords.append((lon, lat))

        if len(coords) >= 3:
            poly = Polygon(coords)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if not poly.is_empty:
                polygons.append(poly)

    if not polygons:
        raise ValueError(f"没有从 KML 中解析出有效 polygon: {path}")

    geom = unary_union(polygons)

    return gpd.GeoDataFrame(
        {"name": ["boundary"]},
        geometry=[geom],
        crs="EPSG:4326",
    )


def load_boundary(path: str) -> gpd.GeoDataFrame:
    suffix = Path(path).suffix.lower()

    if suffix == ".kml":
        return read_kml_boundary(path)

    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")

    if gdf.empty:
        raise ValueError(f"Boundary file is empty: {path}")

    # 合并成一个 geometry，保持和 KML 逻辑一致
    geom = unary_union(gdf.geometry)
    return gpd.GeoDataFrame(
        {"name": ["boundary"]},
        geometry=[geom],
        crs=gdf.crs,
    )


# =========================
# Tile generation from boundary
# =========================
def polygon_to_highres_tiles(
    boundary_gdf: gpd.GeoDataFrame,
    highres_resolution: float,
    window_size: int,
    target_crs: str = "EPSG:32651",
    include_touching: bool = True,
) -> list[Tile]:
    """
    根据边界 polygon / multipolygon 直接生成 high-resolution tiles。

    Args:
        boundary_gdf: 原始边界，通常是 EPSG:4326
        highres_resolution: 最高分辨率，例如 0.3
        window_size: 每个 window 的像素大小，例如 256
        target_crs: 用来建 tile grid 的 CRS，宁波通常可先用 EPSG:32651
        include_touching: True 时只要 tile 与边界接触就算；False 则要求有面积相交

    Returns:
        list[Tile]
    """
    boundary_proj = boundary_gdf.to_crs(target_crs)
    geom = boundary_proj.geometry.unary_union
    prepared_geom = prep(geom)

    tile_span = highres_resolution * window_size
    minx, miny, maxx, maxy = geom.bounds

    col_min = math.floor(minx / tile_span)
    col_max = math.floor((maxx - 1e-9) / tile_span)
    # UTM row indices (positive, used only for geometry intersection)
    utm_row_min = math.floor(miny / tile_span)
    utm_row_max = math.floor((maxy - 1e-9) / tile_span)

    crs_obj = CRS.from_string(target_crs)
    tiles = []

    for col in range(col_min, col_max + 1):
        for utm_row in range(utm_row_min, utm_row_max + 1):
            tile_poly = box(
                col * tile_span,
                utm_row * tile_span,
                (col + 1) * tile_span,
                (utm_row + 1) * tile_span,
            )

            if include_touching:
                keep = prepared_geom.intersects(tile_poly)
            else:
                keep = prepared_geom.intersection(tile_poly).area > 0

            if keep:
                # Convert UTM row to pixel row (negative y_resolution convention):
                # northern edge of tile in UTM = (utm_row+1)*tile_span
                # pixel_y_north = (utm_row+1)*tile_span / (-resolution) = -(utm_row+1)*WINDOW_SIZE
                # pixel_row = -(utm_row + 1)
                pixel_row = -(utm_row + 1)
                tiles.append(
                    Tile(
                        crs=crs_obj,
                        resolution=highres_resolution,
                        col=col,
                        row=pixel_row,
                    )
                )

    # Tile 是 frozen dataclass，可直接去重
    tiles = list(set(tiles))
    tiles.sort(key=lambda t: (t.col, t.row))
    return tiles


# =========================
# Window creation
# =========================
def create_window(ds_path: UPath, metadata: WindowMetadata) -> list[Window]:
    ensure_dataset_initialized(ds_path)
    dataset = Dataset(ds_path)

    group = f"res_{metadata.resolution}"
    window_name = metadata.get_window_name()

    # y_resolution 改为正数
    # rslearn 约定：geo = pixel × resolution
    # x: geo_x = col × res × WINDOW_SIZE（正值，UTM Easting）
    # y: geo_y = row × res × WINDOW_SIZE（正值，UTM Northing，从南往北增大）
    # 所以 y_resolution 应为正数，row 从小到大对应从南往北

    bounds = (
        metadata.col * WINDOW_SIZE,
        metadata.row * WINDOW_SIZE,
        (metadata.col + 1) * WINDOW_SIZE,
        (metadata.row + 1) * WINDOW_SIZE,
    )

    projection = Projection(
        CRS.from_string(metadata.crs),
        metadata.resolution,
        -metadata.resolution,
    )

    time_range = (
        metadata.time - WINDOW_DURATION // 2,
        metadata.time + WINDOW_DURATION // 2,
    )

    window = Window(
        path=Window.get_window_root(ds_path, group, window_name),
        group=group,
        name=window_name,
        projection=projection,
        bounds=bounds,
        time_range=time_range,
    )
    window.save()
    return [window]

def create_windows_only_03(
    ds_path: UPath,
    boundary_gdf: gpd.GeoDataFrame,
    workers: int = 1,
    target_crs: str = "EPSG:32651",
) -> None:
    """
    只根据边界创建 res_0.3 windows。
    """
    ensure_dataset_initialized(ds_path)

    highres_tiles = polygon_to_highres_tiles(
        boundary_gdf=boundary_gdf,
        highres_resolution=HIGH_RESOLUTION,
        window_size=WINDOW_SIZE,
        target_crs=target_crs,
        include_touching=True,
    )

    print(f"have {len(highres_tiles)} high-resolution tiles after de-duplication")

    create_window_jobs = []
    for tile in highres_tiles:
        window_metadata = WindowMetadata(
            str(tile.crs),
            tile.resolution,
            tile.col,
            tile.row,
            WINDOW_CENTER_TIME,
        )
        create_window_jobs.append(
            dict(
                ds_path=ds_path,
                metadata=window_metadata,
            )
        )

    p = multiprocessing.Pool(workers)
    outputs = star_imap(p, create_window, create_window_jobs)
    for _ in tqdm.tqdm(outputs, desc=f"Create res_{HIGH_RESOLUTION} windows", total=len(create_window_jobs)):
        pass

    p.close()
    p.join()


# =========================
# Random sampling within boundary
# =========================
def sample_points_in_boundary(
    boundary_gdf: gpd.GeoDataFrame,
    count: int,
) -> list[tuple[float, float]]:
    """Sample random (lon, lat) points uniformly within the boundary polygon.

    Uses rejection sampling: draw random points from the bounding box and keep
    only those that fall inside the polygon.

    Args:
        boundary_gdf: boundary in any CRS (will be reprojected to EPSG:4326).
        count: number of points to sample.

    Returns:
        list of (lon, lat) tuples in WGS84.
    """
    poly_wgs84 = boundary_gdf.to_crs("EPSG:4326").geometry.unary_union
    prepared = prep(poly_wgs84)
    minx, miny, maxx, maxy = poly_wgs84.bounds

    points: list[tuple[float, float]] = []
    while len(points) < count:
        lon = random.uniform(minx, maxx)
        lat = random.uniform(miny, maxy)
        if prepared.contains(Point(lon, lat)):
            points.append((lon, lat))

    return points


def lonlat_to_tile(
    lonlat: tuple[float, float],
    resolution: float,
    window_size: int,
    target_crs: str,
) -> Tile:
    """Convert a (lon, lat) point to the Tile that contains it.

    Args:
        lonlat: (longitude, latitude) in WGS84.
        resolution: target resolution in projection units per pixel.
        window_size: number of pixels per tile edge.
        target_crs: projected CRS string (e.g. "EPSG:32651").

    Returns:
        Tile at the given resolution containing the point.
    """
    lon, lat = lonlat
    wgs84 = CRS.from_epsg(4326)
    proj_crs = CRS.from_string(target_crs)
    transformer = Transformer.from_crs(wgs84, proj_crs, always_xy=True)
    x, y = transformer.transform(lon, lat)
    tile_span = resolution * window_size
    col = int(math.floor(x / tile_span))
    # pixel_row = floor(-utm_y / tile_span), consistent with y_resolution = -resolution
    row = int(math.floor(-y / tile_span))
    return Tile(crs=proj_crs, resolution=resolution, col=col, row=row)


def create_windows_random(
    ds_path: UPath,
    boundary_gdf: gpd.GeoDataFrame,
    count: int,
    workers: int = 1,
    target_crs: str = "EPSG:32651",
) -> None:
    """Create windows at random locations within the boundary.

    Samples `count` random points inside the boundary, converts each to a
    Tile, de-duplicates, and creates one res_HIGH_RESOLUTION window per tile.

    Args:
        ds_path: rslearn dataset root.
        boundary_gdf: boundary polygon used to constrain sampling.
        count: number of random points to sample (tiles may be fewer after de-dup).
        workers: number of worker processes.
        target_crs: projected CRS used to build the tile grid.
    """
    ensure_dataset_initialized(ds_path)

    print(f"[INFO] sampling {count} random points within boundary...")
    lonlats = sample_points_in_boundary(boundary_gdf, count)

    print(f"[INFO] converting points to tiles...")
    tiles = [
        lonlat_to_tile(ll, HIGH_RESOLUTION, WINDOW_SIZE, target_crs)
        for ll in lonlats
    ]
    tiles = list(set(tiles))
    tiles.sort(key=lambda t: (t.col, t.row))
    print(f"[INFO] {len(tiles)} unique tiles after de-duplication")

    create_window_jobs = []
    for tile in tiles:
        window_metadata = WindowMetadata(
            str(tile.crs),
            tile.resolution,
            tile.col,
            tile.row,
            WINDOW_CENTER_TIME,
        )
        create_window_jobs.append(dict(ds_path=ds_path, metadata=window_metadata))

    p = multiprocessing.Pool(workers)
    outputs = star_imap(p, create_window, create_window_jobs)
    for _ in tqdm.tqdm(
        outputs,
        desc=f"Create res_{HIGH_RESOLUTION} windows (random)",
        total=len(create_window_jobs),
    ):
        pass
    p.close()
    p.join()



##   命令行调用
# python utils/create_windows.py \
#     --ds_path ./dataset_zhenhai \
#     --boundary_path data/zhenhai.kml \
#     --mode grid
# =========================
# CLI
# =========================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create rslearn windows from a boundary file."
    )
    parser.add_argument("--ds_path", type=str, required=True, help="rslearn dataset root")
    parser.add_argument(
        "--boundary_path",
        "--polygon",
        dest="boundary_path",
        type=str,
        required=True,
        help="Path to boundary file (.kml/.geojson/.shp/.gpkg ...)",
    )
    parser.add_argument("--workers", type=int, default=1, help="number of worker processes")
    parser.add_argument(
        "--target_crs",
        type=str,
        default="EPSG:32651",
        help="Projected CRS used to build the tile grid (default: EPSG:32651)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["grid", "random"],
        default="grid",
        help="Window creation mode: 'grid' covers the full boundary, 'random' samples random points (default: grid)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=1000,
        help="Number of random points to sample (only used when --mode random)",
    )
    args = parser.parse_args()

    boundary_gdf = load_boundary(args.boundary_path)

    print("[INFO] boundary loaded")
    print(boundary_gdf)
    print(f"[INFO] boundary CRS: {boundary_gdf.crs}")
    print(f"[INFO] geometry type: {boundary_gdf.geometry.iloc[0].geom_type}")

    if args.mode == "grid":
        create_windows_only_03(
            ds_path=UPath(args.ds_path),
            boundary_gdf=boundary_gdf,
            workers=args.workers,
            target_crs=args.target_crs,
        )
    else:
        create_windows_random(
            ds_path=UPath(args.ds_path),
            boundary_gdf=boundary_gdf,
            count=args.count,
            workers=args.workers,
            target_crs=args.target_crs,
        )


if __name__ == "__main__":
    main()