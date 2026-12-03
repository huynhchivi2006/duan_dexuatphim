"""Legal Public Domain full-length movie embeds (Archive.org) and legal streaming links."""

from typing import Dict
from urllib.parse import quote_plus

# Verified legal Public Domain / Open-License full-length movies on Internet Archive
PUBLIC_DOMAIN_STREAMS: Dict[str, str] = {
    "night of the living dead": "https://archive.org/embed/PhantasmagoriaTheater-NightOfTheLivingDead1968321",
    "metropolis": "https://archive.org/embed/Metropolis1927EnglishVersion",
    "charade": "https://archive.org/embed/la35ca-Cinema_35_-_Charade_1963",
    "the general": "https://archive.org/embed/The_General_Buster_Keaton",
    "his girl friday": "https://archive.org/embed/HisGirlFriday-1940",
    "nosferatu": "https://archive.org/embed/Nosferatu1922",
}


def get_full_movie_embed(title: str) -> str | None:
    """Return an embeddable full-movie player URL if the title is a verified Public Domain film."""
    return PUBLIC_DOMAIN_STREAMS.get(str(title).strip().lower())


def is_public_domain(title: str) -> bool:
    return str(title).strip().lower() in PUBLIC_DOMAIN_STREAMS


def get_legal_watch_links(title: str, year: str = "") -> Dict[str, str]:
    q = quote_plus(f"{title} {year}".strip())
    return {
        "JustWatch": f"https://www.justwatch.com/us/search?q={q}",
        "TMDB": f"https://www.themoviedb.org/search?query={q}",
        "Google TV": f"https://www.google.com/search?q=watch+{q}+online",
    }
