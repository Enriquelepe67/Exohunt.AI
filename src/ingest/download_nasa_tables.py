import argparse
from pathlib import Path
from urllib.parse import quote_plus
import requests

from ..app_utils.io_paths import RAW_DIR

TAP_BASE = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query="

TABLES = {
    "cumulative": "KOI Cumulative Delivery (Kepler)",
    "toi": "TESS Project Candidates (TOI)",
    "k2pandc": "K2 Planets and Candidates",
}

def tap_query_to_csv(table: str, out_csv: Path, select: str = "*", where: str | None = None) -> Path:
    if table not in TABLES:
        raise ValueError(f"Tabla no soportada: {table}. Opciones: {list(TABLES)}")

    adql = f"select {select} from {table}"
    if where:
        adql += f" where {where}"

    url = TAP_BASE + quote_plus(adql) + "&format=csv"
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_csv.write_bytes(resp.content)
    return out_csv

def main(argv=None):
    parser = argparse.ArgumentParser(description="Descargar tablas KOI/TOI/K2 (CSV) desde TAP")
    parser.add_argument("--tables", nargs="+", default=["cumulative", "toi", "k2pandc"])
    parser.add_argument("--where", type=str, default=None, help="ADQL WHERE opcional, p.ej. koi_period>0")
    args = parser.parse_args(argv)

    print("Descargando desde NASA Exoplanet Archive TAP…")
    for t in args.tables:
        out = RAW_DIR / f"{t}.csv"
        print(f"  - {TABLES.get(t, t)}  →  {out}")
        try:
            tap_query_to_csv(t, out, where=args.where)
            print("    OK")
        except Exception as e:
            print(f"    ERROR {t}: {e}")

if __name__ == "__main__":
    main()
