from src.retrieval.arabizi import arabizi_to_arabic, is_arabizi_query


def test_common_derja_words():
    assert arabizi_to_arabic("nejem nekhdem bla contrat?") == "نجم نخدم بلا عقد?"


def test_digits_and_article():
    out = arabizi_to_arabic("9adech men nhar 3otla 3andi fel 3am?")
    assert out.startswith("قداش من نهار عطلة عندي")
    assert "في العام" in out


def test_glued_and_hyphenated_article():
    assert "الشغل" in arabizi_to_arabic("dayret ech-chghol")
    assert "الصغار" in arabizi_to_arabic("chkoun ya5ou e sghar")


def test_pronoun_suffix_is_alef_not_ta_marbuta():
    assert arabizi_to_arabic("fiha") == "فيها"


def test_numbers_and_punctuation_kept():
    out = arabizi_to_arabic("fi doustour 2014, rajel w mra kifkif?")
    assert "2014" in out and out.startswith("في دستور")


def test_detection_helper():
    assert is_arabizi_query("nejem nekhdem?")
    assert not is_arabizi_query("قداش نهار عطلة؟")
