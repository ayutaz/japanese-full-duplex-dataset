import pytest

from jfd.numbers import missing_numbers


@pytest.mark.parametrize("en,ja", [
    ("It has 40,320 arrangements.", "4万320通りです。"),
    ("It has 40,320 arrangements.", "４０，３２０通りです。"),
    ("about 1.5 million people", "およそ150万人"),
    ("at 3:30", "3時30分に"),
    ("at 3:30", "三時半に"),
    ("twenty-five minutes", "25分"),
    ("two hundred eighty-three thousand", "約28万3千"),
    ("fifteen people", "十五人"),
    ("in 1998", "1998年に"),
    ("one of them", "そのうちのひとつ"),
    ("20 percent", "二割"),
    ("half past two on the first try", "一回目で二時半"),
])
def test_equivalent_numbers_are_accepted(en, ja):
    assert missing_numbers(en, ja) == []


@pytest.mark.parametrize("en,ja,miss", [
    ("It costs 40 dollars.", "14ドルです。", [40]),
    ("about 1.5 million people", "およそ15万人", [1500000]),
    ("twenty-five minutes", "20分", [25]),
])
def test_wrong_numbers_are_reported(en, ja, miss):
    assert missing_numbers(en, ja) == miss
