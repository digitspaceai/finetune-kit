import pytest

from finetune_kit.pii import Scrubber, luhn_ok, mykad_ok, thai_id_ok

scrub = Scrubber()


@pytest.mark.parametrize(
    "text, label",
    [
        ("mail tan.wei@example.com today", "EMAIL"),
        ("call +65 9123 4567", "PHONE"),
        ("call +60 12-345 6789", "PHONE"),
        ("SG mobile 9123 4567", "PHONE"),
        ("MY mobile 012-345 6789", "PHONE"),
        ("ID mobile 0812-3456-7890", "PHONE"),
        ("card 4111 1111 1111 1111", "CARD"),
        ("NRIC S1234567D", "ID_NUMBER"),
        ("MyKad 900101-14-5678", "ID_NUMBER"),
        ("NIK 3171234567890123", "ID_NUMBER"),
        ("Thai ID 1-1018-00123-45-8", "ID_NUMBER"),
        ("from 192.168.10.24", "IP"),
    ],
)
def test_finds(text, label):
    cleaned, found = scrub.scrub(text)
    assert found[label] == 1, (cleaned, found)
    assert f"[{label}]" in cleaned


@pytest.mark.parametrize(
    "text",
    [
        "E17 on packer 4, serial PK-2208, stops after 10 min",
        "Manual R4, section 3.2, page 41",
        "Logged on 2026-12-19 at 14:05",
        "Order 4417 for 1,250.00 SGD",
        "Set the regulator to 6 bar, 500 ml line",
        "Version 3.12.4 of the firmware",
    ],
)
def test_leaves_ordinary_text(text):
    cleaned, found = scrub.scrub(text)
    assert not found, found
    assert cleaned == text


def test_names_from_a_list():
    cleaned, found = Scrubber(["Tan Wei", "Siti"]).scrub("Tan Wei and siti checked it")
    assert cleaned == "[NAME] and [NAME] checked it"
    assert found["NAME"] == 2


def test_checksums():
    assert luhn_ok("4111111111111111")
    assert not luhn_ok("4111111111111112")
    assert thai_id_ok("1101800123458")
    assert not thai_id_ok("1101800123450")
    assert mykad_ok("900101145678")
    assert not mykad_ok("901301145678")
