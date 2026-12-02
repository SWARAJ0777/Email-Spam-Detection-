"""Download, parse, clean, and audit the public email corpus.

Everything here is deterministic and offline-friendly once the source archives
are present. No user-submitted content is ever persisted or logged.
"""

from __future__ import annotations

import os
import re
import tarfile
import unicodedata
from email.header import decode_header
from email.parser import BytesParser
from email.policy import default as default_policy
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.request import Request, urlopen

import pandas as pd

from spam_detection.config import DATASET_ARCHIVES, DATASET_BASE_URL, RAW_DATA_DIR


class _HTMLTextParser(HTMLParser):
    """Keep visible HTML text while ignoring style, script, and head contents."""

    _hidden_tags = {"head", "script", "style"}
    _spaced_tags = {"br", "div", "li", "p", "td", "tr", "h1", "h2", "h3"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.hidden_depth = 0
        self.hidden_stack: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        tag = tag.lower()
        if tag in self._hidden_tags:
            self.hidden_depth += 1
            self.hidden_stack.append(tag)
        elif not self.hidden_depth and tag in self._spaced_tags:
            self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._hidden_tags and self.hidden_stack:
            self.hidden_stack.pop()
            self.hidden_depth = max(0, self.hidden_depth - 1)
        elif not self.hidden_depth and tag in self._spaced_tags:
            self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        if not self.hidden_depth:
            self.parts.append(data)


# Control characters that are unsafe or meaningless in text are dropped. We keep
# normal whitespace (space, tab, CR, LF) which `normalize_text` later collapses.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_input(text: str) -> str:
    """Remove NUL/control characters from user-supplied text before processing.

    This is defence-in-depth only: user content is never rendered as raw HTML,
    never executed, and never written to disk or logs.
    """
    if not isinstance(text, str):
        raise TypeError("Message text must be a string.")
    return _CONTROL_CHARS.sub("", text)


def normalize_text(text: str) -> str:
    """Apply the same Unicode and whitespace normalization at train and inference."""
    if not isinstance(text, str):
        raise TypeError("Message text must be a string.")
    normalized = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", normalized).strip()


def _decode_header(value: str | None) -> str:
    if not value:
        return ""
    decoded: list[str] = []
    for part, charset in decode_header(value):
        if isinstance(part, bytes):
            try:
                decoded.append(part.decode(charset or "utf-8", errors="replace"))
            except LookupError:
                decoded.append(part.decode("utf-8", errors="replace"))
        else:
            decoded.append(part)
    return "".join(decoded)


def _part_text(part: object) -> str:
    """Decode a MIME text part, tolerating missing and unknown charsets."""
    try:
        content = part.get_content()  # type: ignore[attr-defined]
        if isinstance(content, str):
            return content
    except (LookupError, UnicodeError, ValueError, TypeError):
        pass

    try:
        payload = part.get_payload(decode=True)  # type: ignore[attr-defined]
    except (LookupError, UnicodeError, ValueError, TypeError):
        payload = None
    if isinstance(payload, bytes):
        charset = part.get_content_charset() or "utf-8"  # type: ignore[attr-defined]
        try:
            return payload.decode(charset, errors="replace")
        except LookupError:
            return payload.decode("utf-8", errors="replace")
    return ""


def extract_email_text(raw_message: bytes) -> str:
    """Parse a raw email and return its decoded subject plus visible text body."""
    message = BytesParser(policy=default_policy).parsebytes(raw_message)
    subject = _decode_header(message.get("subject"))
    body_parts: list[str] = []

    parts = message.walk() if message.is_multipart() else (message,)
    for part in parts:
        if part.is_multipart() or part.get_content_disposition() == "attachment":
            continue
        content_type = part.get_content_type().lower()
        if content_type not in {"text/plain", "text/html"}:
            continue
        text = _part_text(part)
        if content_type == "text/html" and text:
            html_parser = _HTMLTextParser()
            try:
                html_parser.feed(text)
                text = " ".join(html_parser.parts)
            except (ValueError, AssertionError):
                text = ""
        if text:
            body_parts.append(text)

    body = "\n".join(body_parts)
    combined = f"Subject: {subject}\n\n{body}" if subject else body
    return normalize_text(combined)


def _is_readable_archive(path: Path) -> bool:
    try:
        with tarfile.open(path, mode="r:bz2") as archive:
            return any(member.isfile() for member in archive)
    except (OSError, tarfile.TarError):
        return False


def download_archives() -> list[Path]:
    """Download the two official source archives, preserving existing valid files."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []

    for filename in DATASET_ARCHIVES.values():
        destination = RAW_DATA_DIR / filename
        if _is_readable_archive(destination):
            downloaded.append(destination)
            continue

        temporary = destination.with_name(f"{destination.name}.part")
        request = Request(
            f"{DATASET_BASE_URL}{filename}",
            headers={"User-Agent": "SiftMail-email-classifier/1.0"},
        )
        try:
            with urlopen(request, timeout=60) as response, temporary.open("wb") as output:
                while chunk := response.read(1024 * 128):
                    output.write(chunk)
            if not _is_readable_archive(temporary):
                raise ValueError(f"Downloaded archive is not a readable bzip2 tar file: {filename}")
            os.replace(temporary, destination)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        downloaded.append(destination)

    return downloaded


def load_raw_dataset(download_if_missing: bool = False) -> pd.DataFrame:
    """Read one message per archive member; source archive name supplies the label."""
    paths = {label: RAW_DATA_DIR / name for label, name in DATASET_ARCHIVES.items()}
    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing and download_if_missing:
        download_archives()
    elif missing:
        missing_text = ", ".join(missing)
        raise FileNotFoundError(
            f"Missing source archive(s): {missing_text}. Run `python download_data.py` or pass download_if_missing=True."
        )

    records: list[dict[str, str]] = []
    for label, path in paths.items():
        with tarfile.open(path, mode="r:bz2") as archive:
            for member in archive:
                member_path = PurePosixPath(member.name)
                if not member.isfile() or member_path.is_absolute() or ".." in member_path.parts:
                    continue
                filename = member_path.name
                # Corpus emails use a five-digit message ID and a 32-character MD5; skip sidecars such as `cmds`.
                if not re.fullmatch(r"\d{5}\.[0-9a-fA-F]{32}", filename):
                    continue
                stream = archive.extractfile(member)
                if stream is None:
                    continue
                try:
                    text = extract_email_text(stream.read())
                except (ValueError, TypeError, UnicodeError):
                    continue
                records.append({"text": text, "label": label, "source_file": filename, "archive": path.name})

    return pd.DataFrame(records, columns=["text", "label", "source_file", "archive"])


def normalize_label(label: object) -> str:
    """Map common binary label spellings to the canonical ham/spam labels."""
    if pd.isna(label):
        raise ValueError("Target labels must not be missing.")
    value = str(label).strip().casefold().replace("_", "-")
    labels = {
        "ham": "ham",
        "non-spam": "ham",
        "legitimate": "ham",
        "0": "ham",
        "spam": "spam",
        "1": "spam",
    }
    if value not in labels:
        raise ValueError(f"Unexpected target label {label!r}; expected ham or spam.")
    return labels[value]


def clean_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize labels/text, remove empty messages, and resolve exact duplicates."""
    if not {"text", "label"}.issubset(data.columns):
        raise ValueError("Dataset must contain 'text' and 'label' columns.")

    cleaned = data.copy()
    cleaned = cleaned.dropna(subset=["label"])
    cleaned["label"] = cleaned["label"].map(normalize_label)
    cleaned["text"] = cleaned["text"].fillna("").astype(str).map(normalize_text)
    cleaned = cleaned.loc[cleaned["text"].ne("")].copy()

    # Conflicting copies carry ambiguous supervision; omit all copies of that text.
    label_count = cleaned.groupby("text", sort=False)["label"].nunique()
    conflicting_text = label_count[label_count > 1].index
    if len(conflicting_text):
        cleaned = cleaned.loc[~cleaned["text"].isin(conflicting_text)]

    cleaned = cleaned.drop_duplicates(subset="text", keep="first").reset_index(drop=True)
    return cleaned


def dataset_audit(raw_data: pd.DataFrame, cleaned_data: pd.DataFrame) -> dict[str, Any]:
    """Summarise dataset quality: counts, missing, empty, duplicates, conflicts."""
    raw = raw_data.copy()
    raw_labels = raw["label"].map(lambda value: normalize_label(value) if not pd.isna(value) else None)
    raw_text = raw["text"].fillna("").astype(str).map(normalize_text)

    nonempty = raw_text.ne("")
    conflicting = 0
    if nonempty.any():
        label_count = (
            pd.DataFrame({"text": raw_text[nonempty], "label": raw_labels[nonempty]})
            .dropna(subset=["label"])
            .groupby("text", sort=False)["label"]
            .nunique()
        )
        conflicting = int((label_count > 1).sum())

    duplicate_rows = int(raw_text[nonempty].duplicated().sum())

    return {
        "raw_rows_parsed": int(len(raw)),
        "missing_label_rows": int(raw["label"].isna().sum()),
        "empty_text_rows": int((~nonempty).sum()),
        "duplicate_text_rows_removed": duplicate_rows,
        "conflicting_label_texts_removed": conflicting,
        "clean_rows": int(len(cleaned_data)),
        "class_counts_before_cleaning": {
            label: int((raw_labels == label).sum()) for label in ("ham", "spam")
        },
        "class_counts_after_cleaning": {
            label: int((cleaned_data["label"] == label).sum()) for label in ("ham", "spam")
        },
    }
