"""Player position (PG/SG/SF/PF/C) as one numeric feature.

Source: Basketball-Reference season per-game tables
(https://www.basketball-reference.com/leagues/NBA_<year>_per_game.html), which list
one position per player per season. Download them once with

    python -m src.positions

which writes data/player_positions.csv (season, player_name, pos). The game logs have
no position column, so players are matched by name within each season.

Encoding (guard-to-big scale): PG=1, SG=2, SF=3, PF=4, C=5. A listed hybrid such as
"PG-SG" or "SF-PF" gets the average of its parts (1.5, 3.5).
"""

from __future__ import annotations

import re
import time
import unicodedata
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, TEST_SEASONS, TRAIN_SEASONS, VAL_SEASONS

POSITIONS_CSV = DATA_DIR / "player_positions.csv"
POSITION_CODES: dict[str, float] = {"PG": 1, "SG": 2, "SF": 3, "PF": 4, "C": 5, "G": 1.5, "F": 3.5}
BBREF_URL = "https://www.basketball-reference.com/leagues/NBA_{year}_per_game.html"


def encode_position(pos: str) -> float | None:
    """Map 'PG' -> 1 ... 'C' -> 5; hybrids like 'PG-SG' -> mean of the parts."""
    parts = [POSITION_CODES[p] for p in str(pos).upper().replace(" ", "").split("-") if p in POSITION_CODES]
    return float(sum(parts) / len(parts)) if parts else None


def normalize_name(name: str) -> str:
    """Lowercase, strip accents, punctuation and Jr./Sr./II/III so names line up."""
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z ]", "", text.lower().replace("-", " "))
    words = [w for w in text.split() if w not in {"jr", "sr", "ii", "iii", "iv", "v"}]
    return " ".join(words)


class _PerGameTableParser(HTMLParser):
    """Collect (player name, pos) pairs from a Basketball-Reference per-game table."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[tuple[str, str]] = []
        self._stat: str | None = None
        self._row: dict[str, str] = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "tr":
            self._row = {}
        elif tag in ("td", "th") and attrs.get("data-stat") in ("name_display", "player", "pos"):
            self._stat = "pos" if attrs["data-stat"] == "pos" else "name"
            self._row.setdefault(self._stat, "")

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self._stat = None
        elif tag == "tr" and self._row.get("name") and self._row.get("pos"):
            self.rows.append((self._row["name"].strip(), self._row["pos"].strip()))

    def handle_data(self, data):
        if self._stat:
            self._row[self._stat] += data


def fetch_positions(out_path: Path | str = POSITIONS_CSV, pause: float = 4.0) -> pd.DataFrame:
    """Download each season's per-game table and save season, player_name, pos."""
    seasons = [*TRAIN_SEASONS, *VAL_SEASONS, *TEST_SEASONS]
    frames = []
    for season in seasons:
        year = int(season[:4]) + 1  # "2021-22" -> NBA_2022
        req = urllib.request.Request(BBREF_URL.format(year=year), headers={"User-Agent": "Mozilla/5.0"})
        html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore")
        parser = _PerGameTableParser()
        parser.feed(html)
        df = pd.DataFrame(parser.rows, columns=["player_name", "pos"])
        df = df[df["player_name"].ne("League Average")].drop_duplicates("player_name")
        df.insert(0, "season", season)
        frames.append(df)
        print(f"[Positions] {season}: {len(df)} players")
        time.sleep(pause)  # be polite to the site
    out = pd.concat(frames, ignore_index=True)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out


def add_position_feature(
    df_feat: pd.DataFrame,
    feature_cols: list[str],
    positions_path: Path | str = POSITIONS_CSV,
) -> tuple[pd.DataFrame, list[str], dict[str, float]]:
    """Add a `position` column (1-5). Matched by name and season, else the player's
    position in another season. Rows with no match are dropped (reported in `coverage`).
    """
    pos = pd.read_csv(positions_path)
    pos["key"] = pos["player_name"].map(normalize_name)
    pos["position"] = pos["pos"].map(encode_position)
    pos = pos.dropna(subset=["position"])

    by_season = pos.drop_duplicates(["season", "key"]).set_index(["season", "key"])["position"]
    any_season = pos.groupby("key")["position"].median()

    out = df_feat.copy()
    keys = out["player_name"].map(normalize_name)
    exact = pd.Series(list(zip(out["season"], keys)), index=out.index).map(by_season)
    fallback = keys.map(any_season)
    out["position"] = exact.fillna(fallback)

    n_rows = len(out)
    coverage = {
        "rows_same_season": float(exact.notna().mean()),
        "rows_other_season": float((exact.isna() & fallback.notna()).mean()),
        "rows_unmatched": float(out["position"].isna().mean()),
        "players_unmatched": int(out.loc[out["position"].isna(), "player_id"].nunique()),
        "n_rows": n_rows,
    }
    out = out.dropna(subset=["position"]).reset_index(drop=True)
    return out, [*feature_cols, "position"], coverage


if __name__ == "__main__":
    fetch_positions()
