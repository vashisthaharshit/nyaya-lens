from nyaya import legal


def labels(t):
    return [c.label for c in legal.extract_citations(t)]


def test_extracts_qualified_citations():
    assert labels("IPC 302 is now punished under Section 103(1) of the BNS.") == ["IPC 302", "BNS 103(1)"]
    assert labels("Anticipatory bail: BNSS Section 482.") == ["BNSS 482"]
    assert labels("See S. 63 of the Bharatiya Sakshya Adhiniyam, 2023") == ["BSA 63"]
    assert labels("IPC 498A became BNS 85") == ["IPC 498A", "BNS 85"]


def test_convert_both_directions():
    assert legal.convert("IPC", "420")[0].new_section == "318(4)"
    assert legal.convert("CrPC", "438")[0].new_section == "482"
    assert any(m.old_section == "302" for m in legal.convert("BNS", "103"))
    assert legal.convert("IPC", "377")[0].omitted


def test_scoring():
    item = {"must_cite": ["103(1)"], "old_section": "302"}
    stale = legal.score(item, "Murder is under Section 302 IPC.")
    assert not stale.correct and stale.stale
    assert legal.score(item, "It is BNS 103.").correct
    assert legal.score({"expect_omitted": True}, "Section 377 was omitted from the BNS.").correct
