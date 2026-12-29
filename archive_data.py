"""Prepare the public measurement subset for local, offline browsing."""
import csv
import gzip
import io
from pathlib import Path
from zipfile import ZipFile

from train import dataset


def export():
    buf = io.StringIO()
    writer = csv.writer(buf)
    with ZipFile(dataset()) as z, z.open("unique_m.csv") as raw:
        for row in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8")):
            writer.writerow([row["material"].removesuffix("."), row["critical_temp"]])
    Path("measurements.csv.gz").write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))


if __name__ == "__main__":
    export()
