"""Normalize hero spellings in wikitext with Liquipedia's official alias table (Module:HeroNames)."""

import re

# Pick order in the wikitext: t1h1 = EXP ... t1h5 = Roam.
LANES = ["exp", "jungle", "mid", "gold", "roam"]

# Markers for "none / unknown" on the wiki; "1" is a typo on one page.
EMPTY = {"", "none", "default", "unknown", "1"}


def parse_aliases(lua):
    """Contents of the Lua table `['alias'] = 'Name'` -> dict."""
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
