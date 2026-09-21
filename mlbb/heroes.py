"""Menyeragamkan ejaan hero di wikitext memakai tabel alias resmi Liquipedia (Module:HeroNames)."""

import re

# Urutan pick di wikitext: t1h1 = EXP ... t1h5 = Roam.
LANES = ["exp", "jungle", "mid", "gold", "roam"]

# Penanda "tidak ada / tidak diketahui" di wiki; "1" salah ketik di satu halaman.
EMPTY = {"", "none", "default", "unknown", "1"}


def parse_aliases(lua):
    """Isi tabel Lua `['alias'] = 'Nama'` -> dict."""
    pairs = re.findall(r"""\[(['"])(.+?)\1\]\s*=\s*(['"])(.*?)\3""", lua.replace("\\'", "’"))
    return {alias.replace("’", "'").lower(): name.replace("’", "'")
            for _, alias, _, name in pairs if name and name != "default"}


class HeroNames:
    def __init__(self, aliases):
        self.aliases = aliases

    def resolve(self, raw):
        k = raw.strip().lower()
        if k in EMPTY:
            return ""
        if k not in self.aliases:
            raise ValueError(f"Hero tidak dikenal: {raw!r}")
        return self.aliases[k]
