from ..sanitizer import parse_artist_and_title


def parse_video_metadata(raw_title: str, channel: str) -> tuple[str, str]:
    return parse_artist_and_title(raw_title, channel)
