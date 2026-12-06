#!/usr/bin/env python3
"""NASA ADS literature survey for Pleiades variability and astronomical sonification.

Reads the ADS API token from ~/data/.ads_token (never printed or logged)
and saves structured JSON results to /tmp/ads_sonification_results.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import requests

ADS_BASE = "https://api.adsabs.harvard.edu/v1"
OUT_PATH = Path("/tmp/ads_sonification_results.json")


def _load_token() -> str:
    for env_var in ("ADS_API_TOKEN", "ADS_DEV_KEY"):
        val = os.environ.get(env_var)
        if val:
            return val.strip()
    for candidate in ("/Users/benpope/data/.ads_token", "~/.ads/dev_key"):
        p = Path(candidate).expanduser()
        if p.exists():
            return p.read_text(encoding="utf-8").strip()
    raise FileNotFoundError("ADS API token not found in env or ~/data/.ads_token")


def ads_search(
    session: requests.Session,
    query: str,
    fl: str = "bibcode,title,author,first_author,year,pub,volume,page,doi,identifier,citation_count,read_count,abstract,property,doctype",
    rows: int = 50,
    sort: str = "citation_count desc",
    fq: str | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "q": query,
        "fl": fl,
        "rows": rows,
        "start": 0,
        "sort": sort,
    }
    if fq:
        params["fq"] = fq
    resp = session.get(f"{ADS_BASE}/search/query", params=params, timeout=60)
    if resp.status_code != 200:
        raise RuntimeError(f"ADS query failed ({resp.status_code}) for {query!r}: {resp.text[:400]}")
    body = resp.json()["response"]
    return {
        "query": query,
        "fq": fq,
        "numFound": body["numFound"],
        "returned": len(body["docs"]),
        "ratelimit_remaining": resp.headers.get("X-RateLimit-Remaining"),
        "docs": body["docs"],
    }


def main() -> None:
    token = _load_token()
    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {token}"

    queries: dict[str, tuple[str, int, str, str | None]] = {
        # (a) Pleiades bright stars, K2/TESS variability, rotation & asteroseismology
        "pleiades_core_bibcodes": (
            'bibcode:("2017MNRAS.471.2882W" OR "2019ApJS..245....8P" OR '
            '"2016AJ....152..113R" OR "2016AJ....152..114R" OR "2016AJ....152..115R" OR '
            '"2020Natur.581..147B" OR "2023ApJ...946L..10B" OR "2022MNRAS.510.1748M")',
            25,
            "citation_count desc",
            None,
        ),
        "pleiades_asteroseismology": (
            'abs:(Pleiades AND (asteroseismology OR "delta Scuti" OR "SPB" OR "B-type" OR "pulsat*" OR "Maia" OR "Pleione" OR "Alcyone" OR "Merope"))',
            40,
            "citation_count desc",
            "collection:astronomy",
        ),
        "pleiades_k2_tess_recent": (
            'abs:(Pleiades AND (K2 OR TESS) AND (variability OR rotation OR pulsation OR flare OR oscillation OR eclipsing)) year:2016-2026',
            35,
            "citation_count desc",
            "collection:astronomy",
        ),
        "white2017_citations": (
            'citations(bibcode:2017MNRAS.471.2882W)',
            30,
            "citation_count desc",
            None,
        ),
        # (b) Astronomical light-curve & asteroseismology sonification
        "sonification_astro_broad": (
            'abs:(sonification AND (astronomy OR "light curve" OR asteroseismology OR stellar OR Kepler OR TESS))',
            80,
            "citation_count desc",
            "collection:astronomy",
        ),
        "sonification_astro_recent": (
            'abs:(sonification AND (astronomy OR astrophysics OR "light curve" OR asteroseismology OR stellar OR pulsar OR exoplanet)) year:2022-2026',
            80,
            "date desc",
            "collection:astronomy",
        ),
        "audification_astro": (
            'abs:(audification AND (stellar OR astronomy OR asteroseismology OR solar OR helioseismology OR pulsar OR "light curve" OR space))',
            50,
            "citation_count desc",
            None,
        ),
        "sonification_named_tools_authors": (
            '(abs:(astronify OR sonoUno OR xSonify OR StarSound OR "SYSTEM Sounds" OR "STRAUSS") AND (sonification OR astronomy OR audio)) '
            'OR (author:"Zanella, A" AND abs:sonification) '
            'OR (author:"Trayford" AND abs:sonification) '
            'OR (author:"Diaz-Merced" AND abs:sonification) '
            'OR (author:"Casado, J" AND abs:sonification) '
            'OR (author:"Tucker Brown" AND abs:sonification) '
            'OR (author:"Kollath" AND abs:(sonification OR music OR stellar)) '
            'OR (author:"Garcia Riber" AND abs:sonification) '
            'OR (author:"Cooke, J" AND abs:sonification) '
            'OR (author:"Harrison, C" AND abs:sonification) '
            'OR (author:"Alexander, R" AND abs:(audification OR sonification))',
            80,
            "citation_count desc",
            None,
        ),
        "asteroseismology_music_sound": (
            'abs:((asteroseismology OR helioseismology OR "stellar oscillations" OR "pulsating stars" OR "delta Scuti" OR "solar-like oscillations") '
            'AND (sonification OR audification OR "audible sound" OR "musical" OR "human ear" OR "audio"))',
            50,
            "citation_count desc",
            None,
        ),
        "kollath_russo_fleming_specific": (
            '(author:"Kollath" AND (abs:(sonification OR music OR musical OR audio OR audible) OR title:(music OR sound OR sonification))) '
            'OR (author:"Russo, M" AND abs:(sonification OR music OR audio)) '
            'OR (author:"Fleming, S" AND abs:sonification) '
            'OR (author:"Brasseur, C" AND abs:sonification) '
            'OR (author:"Kolenberg" AND abs:(sonification OR music OR audio)) '
            'OR (author:"Chaplin" AND abs:(sonification OR audification OR music)) '
            'OR (author:"Aerts" AND abs:(sonification OR audification OR music)) '
            'OR (author:"Bedding" AND abs:(sonification OR audification OR music))',
            50,
            "citation_count desc",
            None,
        ),
        "pleiades_extended_bibcodes": (
            'bibcode:("2017MNRAS.471.2882W" OR "2019ApJS..245....8P" OR '
            '"2016AJ....152..113R" OR "2016AJ....152..114R" OR "2016AJ....152..115S" OR '
            '"2020Natur.581..147B" OR "2023ApJ...946L..10B" OR "2022MNRAS.511.5718M" OR '
            '"2016AJ....151..112D" OR "2019A&A...622A.133I" OR "2021A&A...645A..42I" OR '
            '"2022NatAs...6.1241Z" OR "2022NatAs...6.1249M" OR "2022NatAs...6...22H" OR '
            '"2022MNRAS.516.5674T" OR "2023RASTI...2..387T" OR "2025JOSS...10.7875T" OR '
            '"2024RASTI...3..625C" OR "2024AJ....167..150G" OR "2019IAUS..339..251C" OR '
            '"2012IAUS..285..133D" OR "2014JGRA..119.5259A" OR "2022FrASS...9.7172A" OR '
            '"2024arXiv240511382G" OR "2026MNRAS.552g1676A" OR "2024ascl.soft08005B" OR '
            '"2021AmJAA...9...42C" OR "2022RMxAC..54....1F" OR "2022RMxAC..54...28G")',
            50,
            "citation_count desc",
            None,
        ),
    }

    results: dict[str, Any] = {}
    for name, (q, rows, sort, fq) in queries.items():
        res = ads_search(session, q, rows=rows, sort=sort, fq=fq)
        results[name] = res
        print(
            f"[{name}] numFound={res['numFound']} returned={res['returned']} "
            f"rate_rem={res['ratelimit_remaining']}"
        )

    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved results to {OUT_PATH}")


if __name__ == "__main__":
    main()
