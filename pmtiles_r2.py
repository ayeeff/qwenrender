"""Minimal PMTiles v3 reader over Cloudflare R2 (S3 API) plus a tile-block stitcher for qwenrender.

Range-read access: the header and root directory are read once, leaf directories are cached, and
tiles are fetched individually by (z, x, y). Compression 0/1 (none) and 2 (gzip) are supported,
which covers the globe parcel archives (gzip internal directories, uncompressed webp tiles).
Tile-id / directory lookup mirrors the official pmtiles-js implementation.
"""

from __future__ import annotations

import gzip
import io
import json
import math
import struct

HEADER_STRUCT = struct.Struct("<7sB11Q6B4iB2i")
HEADER_SIZE_BYTES = 127


def _varint(buf: bytes, pos: int):
    shift = 0
    val = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _deserialize_directory(buf: bytes):
    pos = 0
    n, pos = _varint(buf, pos)
    ids, last = [], 0
    for _ in range(n):
        v, pos = _varint(buf, pos)
        last += v
        ids.append(last)
    runs = []
    for _ in range(n):
        v, pos = _varint(buf, pos)
        runs.append(v)
    lens = []
    for _ in range(n):
        v, pos = _varint(buf, pos)
        lens.append(v)
    offs = []
    for i in range(n):
        v, pos = _varint(buf, pos)
        if v == 0 and i > 0:
            offs.append(offs[-1] + lens[i - 1])
        else:
            offs.append(v - 1)
    return list(zip(ids, runs, lens, offs))


def _rotate(n, x, y, rx, ry):
    if ry == 0:
        if rx != 0:
            return n - 1 - y, n - 1 - x
        return y, x
    return x, y


def zxy_to_tile_id(z: int, x: int, y: int) -> int:
    """PMTiles v3 Hilbert-curve tile id (port of pmtiles-js zxyToTileId)."""
    if z > 26:
        raise ValueError("zoom level exceeds PMTiles limit (26)")
    if x >= (1 << z) or y >= (1 << z):
        raise ValueError("tile x/y outside zoom level bounds")
    acc = ((1 << z) * (1 << z) - 1) // 3
    a = z - 1
    tx, ty = x, y
    while a >= 0:
        s = 1 << a
        rx = tx & s
        ry = ty & s
        acc += ((3 * rx) ^ ry) * (1 << a)
        tx, ty = _rotate(s, tx, ty, rx, ry)
        a -= 1
    return acc


def _find_tile(entries, tile_id: int):
    m, n = 0, len(entries) - 1
    while m <= n:
        k = (n + m) >> 1
        cmp = tile_id - entries[k][0]
        if cmp > 0:
            m = k + 1
        elif cmp < 0:
            n = k - 1
        else:
            return entries[k]
    if n >= 0:
        e = entries[n]
        if e[1] == 0:
            return e
        if tile_id - e[0] < e[1]:
            return e
    return None


def _decompress(data: bytes, compression: int) -> bytes:
    if compression in (0, 1):
        return data
    if compression == 2:
        return gzip.decompress(data)
    raise NotImplementedError(f"PMTiles compression {compression} is not supported")


def lonlat_to_tile(lon: float, lat: float, z: int):
    n = 1 << z
    x = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(lat)
    y = int((1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * n)
    return max(0, min(n - 1, x)), max(0, min(n - 1, y))


class R2Pmtiles:
    """Read-only PMTiles v3 archive stored in an S3-compatible bucket (Cloudflare R2)."""

    def __init__(self, s3, bucket: str, key: str):
        self.s3 = s3
        self.bucket = bucket
        self.key = key
        self._dir_cache: dict = {}
        raw = self._get(0, 16384)
        if raw[:7] != b"PMTiles":
            raise ValueError(f"{key}: not a PMTiles archive")
        vals = HEADER_STRUCT.unpack_from(raw, 0)
        (spec, root_off, root_len, meta_off, meta_len, leaf_off, leaf_len,
         tile_off, tile_len, n_addr, n_entries, _n_contents, clustered, internal_comp,
         tile_comp, tile_type, min_zoom, max_zoom, min_lon, min_lat, max_lon, max_lat,
         center_zoom, center_lon, center_lat) = vals[1:]
        self.header = {
            "spec_version": spec,
            "root_dir_offset": root_off, "root_dir_length": root_len,
            "json_metadata_offset": meta_off, "json_metadata_length": meta_len,
            "leaf_dir_offset": leaf_off, "leaf_dir_length": leaf_len,
            "tile_data_offset": tile_off, "tile_data_length": tile_len,
            "num_addressed_tiles": n_addr, "num_tile_entries": n_entries,
            "clustered": bool(clustered),
            "internal_compression": internal_comp, "tile_compression": tile_comp,
            "tile_type": tile_type, "min_zoom": min_zoom, "max_zoom": max_zoom,
            "bounds": [min_lon / 1e7, min_lat / 1e7, max_lon / 1e7, max_lat / 1e7],
            "center": [center_lon / 1e7, center_lat / 1e7, center_zoom],
        }
        if root_off + root_len <= len(raw):
            root_bytes = raw[root_off:root_off + root_len]
        else:
            root_bytes = self._get(root_off, root_len)
        self.root_dir = _deserialize_directory(_decompress(root_bytes, internal_comp))

    def _get(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        r = self.s3.get_object(Bucket=self.bucket, Key=self.key,
                               Range=f"bytes={offset}-{offset + length - 1}")
        return r["Body"].read()

    def metadata(self) -> dict:
        h = self.header
        raw = self._get(h["json_metadata_offset"], h["json_metadata_length"])
        return json.loads(_decompress(raw, h["internal_compression"]).decode("utf-8"))

    def _directory(self, off: int, length: int):
        k = (off, length)
        if k not in self._dir_cache:
            self._dir_cache[k] = _deserialize_directory(
                _decompress(self._get(off, length), self.header["internal_compression"])
            )
        return self._dir_cache[k]

    def get_tile(self, z: int, x: int, y: int):
        h = self.header
        if z < h["min_zoom"] or z > h["max_zoom"]:
            return None
        tile_id = zxy_to_tile_id(z, x, y)
        directory = self.root_dir
        for _ in range(4):
            e = _find_tile(directory, tile_id)
            if e is None:
                return None
            _tid, run, length, off = e
            if run > 0:
                data = self._get(h["tile_data_offset"] + off, length)
                return _decompress(data, h["tile_compression"])
            directory = self._directory(h["leaf_dir_offset"] + off, length)
        raise RuntimeError("PMTiles directory depth exceeded")


def stitch_tile_block(archive: R2Pmtiles, lat: float, lon: float, zoom: int = 15, radius: int = 1,
                      tile_size: int = 512, fill=(76, 140, 168)):
    """Fetch a (2*radius+1)^2 block of z<zoom> tiles around lat/lon and stitch into one RGB image."""
    from PIL import Image

    cx, cy = lonlat_to_tile(lon, lat, zoom)
    size = 2 * radius + 1
    canvas = Image.new("RGB", (size * tile_size, size * tile_size), fill)
    missing = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            x, y = cx + dx, cy + dy
            data = archive.get_tile(zoom, x, y)
            if data is None:
                missing.append([zoom, x, y])
                continue
            try:
                tile = Image.open(io.BytesIO(data)).convert("RGB")
                if tile.size != (tile_size, tile_size):
                    tile = tile.resize((tile_size, tile_size), Image.LANCZOS)
                canvas.paste(tile, ((dx + radius) * tile_size, (dy + radius) * tile_size))
            except Exception as exc:  # noqa: BLE001
                missing.append([zoom, x, y])
                print(f"[pmtiles] bad tile z{zoom}/{x}/{y}: {exc}", flush=True)
    info = {"zoom": zoom, "center_tile": [cx, cy], "radius": radius, "block_tiles": size,
            "block_px": [size * tile_size, size * tile_size], "missing": missing}
    return canvas, info
