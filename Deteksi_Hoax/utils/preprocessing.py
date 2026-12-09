
import re

def hapus_tags(title):
    cleaned = re.sub(
        r'^\s*[\[\(][^\]\)]+[\]\)]\s*',
        '',
        str(title)
    )
    return cleaned.strip()


def preprocessing_title(title):
    if not isinstance(title, str):
        return ""

    title = hapus_tags(title)
    title = title.lower()

    return title
