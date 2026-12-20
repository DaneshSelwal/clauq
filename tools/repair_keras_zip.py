"""Rebuild a .keras archive whose central directory offsets are shifted.

One study checkpoint (6-Band ``AlexNet_CNN_best.keras``) has its entries at the start of the
file but a central directory that points tens of megabytes further on, so Keras refuses to
open it. This tool reads every entry at its true position, checks its CRC-32 against the
directory, and writes a clean archive. It refuses to write anything if a check fails.

    python tools/repair_keras_zip.py broken.keras repaired.keras
"""

import argparse
import struct
import zipfile
import zlib
from pathlib import Path


def repair(source, target):
    with open(source, "rb") as fp, zipfile.ZipFile(fp) as z:
        infos = z.infolist()
        # zipfile adds the gap between the recorded and actual directory position to every
        # header offset; the entries here sit at their recorded offsets, so undo that shift.
        shift = min(i.header_offset for i in infos)
        entries = []
        for info in infos:
            fp.seek(info.header_offset - shift)
            header = fp.read(30)
            if header[:4] != b"PK\x03\x04":
                raise ValueError(f"No local header for {info.filename}")
            name_len, extra_len = struct.unpack("<HH", header[26:30])
            fp.seek(name_len + extra_len, 1)
            raw = fp.read(info.compress_size)
            if info.compress_type == zipfile.ZIP_DEFLATED:
                data = zlib.decompress(raw, -15)
            elif info.compress_type == zipfile.ZIP_STORED:
                data = raw
            else:
                raise ValueError(f"Unsupported compression for {info.filename}")
            if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
                raise ValueError(f"CRC or size mismatch for {info.filename}")
            entries.append((info.filename, data))
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED, allowZip64=True) as out:
        for name, data in entries:
            out.writestr(name, data)
    return shift, [name for name, _ in entries]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    shift, names = repair(args.source, args.target)
    print(
        f"Rebuilt {args.target} ({', '.join(names)}); directory shift was {shift} bytes"
    )


if __name__ == "__main__":
    main()
