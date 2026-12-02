"""Download the selected official Apache SpamAssassin email archives."""

from spam_detection.data import download_archives


if __name__ == "__main__":
    for archive_path in download_archives():
        print(f"Ready: {archive_path}")