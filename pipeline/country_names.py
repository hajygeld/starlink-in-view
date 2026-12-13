"""Official English names for the countries and areas on the page.

Sovereign states get their formal name from the UN terminology database (UNTERM), for example
"State of Israel", "Kingdom of Sweden" and "Russian Federation" (static/un_formal_names.csv).
Other areas listed by the UN Statistics Division (M49) get the UN's name for them, for example
"Faroe Islands" (static/un_m49_names.csv). Natural Earth areas that the UN list does not cover (Taiwan, Kosovo, leased or disputed areas)
keep Natural Earth's long name, so no name on the page is abbreviated. Natural Earth's short
name is kept as NAME_SHORT so that the page's country filter still finds "Vietnam" or "Turkey".

Natural Earth's own codes (ADM0_A3) match ISO 3166 for almost every country; the few that do
not are mapped explicitly. Areas that Natural Earth splits off from a country, such as Baikonur
or the Indian Ocean Territories, keep their own name rather than the country's.

    python pipeline/country_names.py ext/ne/ne_10m_admin_0_countries.shp static/un_m49_names.csv         --formal static/un_formal_names.csv --out static/countries.csv
"""
from __future__ import annotations

import argparse

import geopandas as gpd
import pandas as pd

# Natural Earth code -> ISO 3166 alpha-3, where they differ for the same country or area
NE_TO_ISO = {"SDS": "SSD", "PSX": "PSE", "SAH": "ESH", "ALD": "ALA"}
# Common names and abbreviations people type into the page's country filter
SEARCH_EXTRA = {"USA": ["USA", "US", "United States", "America"], "GBR": ["UK", "Britain", "Great Britain", "England"],
                "CIV": ["Ivory Coast"], "CZE": ["Czech Republic"], "TUR": ["Turkey"], "VAT": ["Vatican"],
                "NLD": ["Holland"], "MMR": ["Burma"], "SWZ": ["Swaziland"], "CPV": ["Cape Verde"],
                "TLS": ["East Timor"], "MKD": ["Macedonia"], "COD": ["DR Congo", "DRC"], "PRK": ["North Korea"],
                "KOR": ["South Korea"], "RUS": ["Russia"], "LAO": ["Laos"], "VNM": ["Vietnam"], "IRN": ["Iran"],
                "SYR": ["Syria"], "BOL": ["Bolivia"], "VEN": ["Venezuela"], "TZA": ["Tanzania"], "MDA": ["Moldova"]}
# Natural Earth long names that still contain abbreviations
NE_LONG_NAMES = {"CNM": "United Nations Buffer Zone in Cyprus", "USG": "United States Naval Base Guantanamo Bay"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ne")
    ap.add_argument("m49")
    ap.add_argument("--formal", required=True, help="UNTERM formal names of states (iso_a3, short, formal)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ne = gpd.read_file(a.ne, ignore_geometry=True)
    un = pd.read_csv(a.m49, dtype=str, keep_default_na=False).set_index("iso_a3")["name"]
    formal = pd.read_csv(a.formal, dtype=str, keep_default_na=False).set_index("iso_a3")["formal"]
    rows = []
    for r in ne.itertuples():
        iso = NE_TO_ISO.get(r.ADM0_A3, r.ADM0_A3 if r.ADM0_A3 == r.ISO_A3_EH else None)
        name, source = (formal.get(iso), "UNTERM") if iso in formal else (un.get(iso), "UN M49") if iso in un else (None, None)
        shown = name or NE_LONG_NAMES.get(r.ADM0_A3, r.NAME_LONG)
        search = [x for x in dict.fromkeys([r.NAME, r.NAME_LONG, *SEARCH_EXTRA.get(r.ADM0_A3, [])]) if x and x != shown]
        rows.append((r.ADM0_A3, shown, r.NAME, " | ".join(search), source or "Natural Earth"))
    out = pd.DataFrame(rows, columns=["ADM0_A3", "NAME", "NAME_SHORT", "SEARCH", "NAME_SOURCE"]).sort_values("ADM0_A3")
    out.to_csv(a.out, index=False, lineterminator="\n")
    print(f"{len(out)} areas: " + ", ".join(f"{n} from {k}" for k, n in out.NAME_SOURCE.value_counts().items()))
    print(out[out.NAME_SOURCE == "Natural Earth"].to_string(index=False))


if __name__ == "__main__":
    main()
