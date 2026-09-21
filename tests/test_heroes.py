import pytest

from mlbb.heroes import HeroNames, parse_aliases

LUA = r"""return {
	['phoveus'] = 'Phoveus',
	['phove'] = 'Phoveus',
	['chang\'e'] = 'Chang\'e',
	['default'] = 'default',
	['none'] = ''
}"""


def test_hero_names():
    names = HeroNames(parse_aliases(LUA))
    assert names.resolve(" Phove ") == "Phoveus"
    assert names.resolve("chang'e") == "Chang'e"
    assert names.resolve("none") == names.resolve("") == ""
    with pytest.raises(ValueError):
        names.resolve("tidakada")
