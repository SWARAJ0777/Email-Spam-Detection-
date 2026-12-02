import io
import tarfile

import pandas as pd

from spam_detection import data as data_module
from spam_detection.data import clean_dataset, extract_email_text, normalize_text


def test_normalize_text_collapses_unicode_and_whitespace():
    assert normalize_text("  ＦＲＥＥ\n\toffer  ") == "FREE offer"


def test_extracts_subject_and_multipart_text_without_attachment():
    raw_email = b"""From: sender@example.org
Subject: =?utf-8?q?Project_update?=
MIME-Version: 1.0
Content-Type: multipart/alternative; boundary=mail-boundary

--mail-boundary
Content-Type: text/plain; charset=utf-8

The project meeting starts at noon.
--mail-boundary
Content-Type: text/html; charset=utf-8

<html><head><title>hidden</title></head><body><p>Project <b>meeting</b></p><script>secret</script></body></html>
--mail-boundary
Content-Type: application/octet-stream
Content-Disposition: attachment; filename=report.bin
Content-Transfer-Encoding: base64

U0VDUkVU
--mail-boundary--
"""
    text = extract_email_text(raw_email)
    assert "Subject: Project update" in text
    assert "meeting starts at noon" in text
    assert "Project meeting" in text
    assert "hidden" not in text
    assert "secret" not in text.lower()


def test_loader_skips_archive_sidecar_command_files(tmp_path, monkeypatch):
    archives = {"ham": "ham.tar.bz2", "spam": "spam.tar.bz2"}
    monkeypatch.setattr(data_module, "RAW_DATA_DIR", tmp_path)
    monkeypatch.setattr(data_module, "DATASET_ARCHIVES", archives)
    raw_message = b"From: sender@example.org\nSubject: Meeting\n\nTeam meeting at noon.\n"

    for label, filename in archives.items():
        with tarfile.open(tmp_path / filename, mode="w:bz2") as archive:
            for member_name, payload in (
                (f"{label}/00001.{('a' if label == 'ham' else 'b') * 32}", raw_message),
                (f"{label}/cmds", b"not an email: shell commands"),
            ):
                member = tarfile.TarInfo(member_name)
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))

    loaded = data_module.load_raw_dataset()
    assert len(loaded) == 2
    assert set(loaded["label"]) == {"ham", "spam"}
    assert all("shell commands" not in text for text in loaded["text"])


def test_clean_dataset_drops_missing_empty_duplicate_and_conflicting_rows():
    frame = pd.DataFrame(
        {
            "text": ["A useful email", "  A useful email  ", "Same message", "Same message", "   ", None, "Unknown target"],
            "label": ["legitimate", "ham", "ham", "spam", "spam", "spam", None],
        }
    )
    cleaned = clean_dataset(frame)
    assert cleaned[["text", "label"]].to_dict("records") == [{"text": "A useful email", "label": "ham"}]


def test_clean_dataset_rejects_unrecognized_labels():
    frame = pd.DataFrame({"text": ["body"], "label": ["maybe"]})
    try:
        clean_dataset(frame)
    except ValueError as error:
        assert "Unexpected target label" in str(error)
    else:
        raise AssertionError("Unknown labels must not be silently guessed.")