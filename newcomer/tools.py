"""Tools of the Newcomer agent.

No country is hard-coded: every fact comes from a free public source at
question time, so the agent works for any city in any country.

==================  ===========================================
Tool                Source
==================  ===========================================
find_places         OpenStreetMap (Nominatim + Overpass API)
country_facts       Wikidata (SPARQL)
local_guide         Wikivoyage, with Wikipedia as fallback
search_official     DuckDuckGo search, official sites first
read_webpage        the page itself (text only)
public_holidays     Nager.Date
weather_forecast    Open-Meteo
convert_currency    Frankfurter (European Central Bank rates)
remember / forget   local SQLite memory
add_task / ...      local SQLite memory (moving checklist)
==================  ===========================================
"""

import json
import math
import re
from datetime import date
from html.parser import HTMLParser
from urllib.parse import urlparse

from newcomer.http import FetchError, cached_call, get_json, get_text, post_json
from newcomer.memory import Memory
from newcomer.guard import safe_memory_value

# ---------------------------------------------------------------------------
# Geocoding
# ---------------------------------------------------------------------------


def geocode(place: str) -> dict:
    """Return {'name', 'lat', 'lon', 'country_code'} for a place name."""
    results = get_json(
        "https://nominatim.openstreetmap.org/search",
        params={"q": place, "format": "jsonv2", "limit": 1, "addressdetails": 1},
    )
    if not results:
        raise LookupError(f"I could not find a place called '{place}'.")
    best = results[0]
    return {
        "name": best.get("display_name", place),
        "lat": float(best["lat"]),
        "lon": float(best["lon"]),
        "country_code": best.get("address", {}).get("country_code", "").upper(),
    }


def _distance_m(lat1, lon1, lat2, lon2) -> int:
    """Great-circle distance in metres (haversine)."""
    r = 6_371_000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return int(2 * r * math.asin(math.sqrt(a)))


# ---------------------------------------------------------------------------
# Places (OpenStreetMap)
# ---------------------------------------------------------------------------

# category -> (Overpass tag filters, default search radius in metres)
PLACE_CATEGORIES = {
    "supermarket": (['["shop"="supermarket"]'], 1500),
    "pharmacy": (['["amenity"="pharmacy"]'], 1500),
    "hospital": (['["amenity"="hospital"]'], 8000),
    "doctor": (['["amenity"~"^(doctors|clinic)$"]'], 2500),
    "dentist": (['["amenity"="dentist"]'], 2500),
    "town_hall": (['["amenity"="townhall"]'], 6000),
    "police": (['["amenity"="police"]'], 5000),
    "post_office": (['["amenity"="post_office"]'], 2500),
    "bank": (['["amenity"="bank"]'], 2000),
    "atm": (['["amenity"="atm"]'], 1000),
    "train_station": (['["railway"="station"]'], 6000),
    "public_transport": (['["public_transport"="station"]'], 2000),
    "library": (['["amenity"="library"]'], 4000),
    "coworking": (['["amenity"="coworking_space"]', '["office"="coworking"]'], 5000),
    "gym": (['["leisure"="fitness_centre"]'], 2500),
    "laundry": (['["shop"~"^(laundry|dry_cleaning)$"]'], 2500),
    "phone_shop": (['["shop"="mobile_phone"]'], 2500),
    "bicycle_shop": (['["shop"="bicycle"]'], 3000),
    "furniture": (['["shop"~"^(furniture|doityourself)$"]'], 8000),
    "market": (['["amenity"="marketplace"]'], 4000),
    "park": (['["leisure"="park"]["name"]'], 2000),
    "cafe": (['["amenity"="cafe"]'], 1000),
    "bar": (['["amenity"~"^(bar|pub|biergarten)$"]'], 1000),
    "restaurant": (['["amenity"="restaurant"]'], 1000),
    "fast_food": (['["amenity"="fast_food"]'], 1000),
    "school": (['["amenity"~"^(school|kindergarten)$"]'], 2500),
    "university": (['["amenity"~"^(university|college)$"]'], 8000),
    "embassy": (['["office"="diplomatic"]', '["amenity"="embassy"]'], 20000),
    "language_school": (['["amenity"="language_school"]'], 8000),
}

def _is_public_host(host: str) -> bool:
    """False for this computer and private networks (blocks requests like
    'read http://localhost:11434', i.e. server-side request forgery)."""
    import ipaddress
    import socket
    if not host or host.lower() in ("localhost",) or host.lower().endswith((".local", ".internal")):
        return False
    try:
        addresses = {info[4][0] for info in socket.getaddrinfo(host, None)}
    except OSError:
        return False
    for address in addresses:
        ip = ipaddress.ip_address(address.split("%")[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False
    return True


_DIET_WORDS = ("vegetarian", "vegan", "halal", "kosher", "gluten_free")


def _cuisine_filters(cuisine: str) -> list:
    """Overpass filters for food places of one kind (OpenStreetMap tags)."""
    food = '["amenity"~"^(restaurant|fast_food|cafe)$"]'
    if cuisine in _DIET_WORDS:
        return [f'{food}["diet:{cuisine}"~"^(yes|only)$"]', f'{food}["cuisine"~"{cuisine}",i]']
    return [f'{food}["cuisine"~"{cuisine}",i]']


_DAYS = {"Mo": "Mon", "Tu": "Tue", "We": "Wed", "Th": "Thu", "Fr": "Fri", "Sa": "Sat", "Su": "Sun"}


def _readable_hours(hours: str) -> str:
    """'Mo-We,Fr 09:00-18:00; Su,PH off' -> 'Mon-Wed, Fri 09:00-18:00; Sun, public
    holidays closed'. Small models misread the compact OpenStreetMap syntax."""
    if not hours:
        return ""
    if hours.strip() == "24/7":
        return "24 hours, every day"
    text = re.sub(r"\b(Mo|Tu|We|Th|Fr|Sa|Su)\b", lambda m: _DAYS[m.group(1)], hours)
    text = re.sub(r"\bPH\b", "public holidays", text)
    text = re.sub(r"\b(off|closed)\b", "closed", text)
    text = re.sub(r",(?=\S)", ", ", text)
    return text.replace(";", " |")


# Public Overpass servers are often busy, so several mirrors are tried.
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]


def _overpass(query: str) -> list:
    last_error = None
    for url in OVERPASS_URLS:
        try:
            return post_json(url, data={"data": query}).get("elements", [])
        except FetchError as exc:
            last_error = exc
    raise FetchError(f"OpenStreetMap is not answering right now ({last_error}).")


def _nominatim_places(category: str, location: str) -> list:
    """Fallback when every Overpass server is busy: Nominatim understands
    phrases like 'pharmacy in Mechelen'."""
    phrase = category.replace("_", " ")
    results = get_json(
        "https://nominatim.openstreetmap.org/search",
        params={"q": f"{phrase} in {location}", "format": "jsonv2", "limit": 10},
    )
    return [
        {
            "tags": {"name": r.get("name") or r["display_name"].split(",")[0]},
            "lat": float(r["lat"]),
            "lon": float(r["lon"]),
            "address": ", ".join(r["display_name"].split(", ")[1:3]),
        }
        for r in results or []
    ]


# ---------------------------------------------------------------------------
# Country facts (Wikidata)
# ---------------------------------------------------------------------------

_COUNTRY_SPARQL = """
SELECT ?countryLabel ?iso
 (GROUP_CONCAT(DISTINCT ?capitalLabel; separator=", ") AS ?capitals)
 (GROUP_CONCAT(DISTINCT ?cur; separator=", ") AS ?currencies)
 (GROUP_CONCAT(DISTINCT ?langLabel; separator=", ") AS ?languages)
 (GROUP_CONCAT(DISTINCT ?phone; separator=", ") AS ?phones)
 (GROUP_CONCAT(DISTINCT ?emLabel; separator=", ") AS ?emergency)
 (GROUP_CONCAT(DISTINCT ?driveLabel; separator=", ") AS ?driving)
 (MAX(?pop) AS ?population)
WHERE {
 { ?country rdfs:label "%(q)s"@en } UNION { ?country skos:altLabel "%(q)s"@en }
 UNION { ?country wdt:P297 "%(Q)s" }
 ?country wdt:P297 ?iso.
 OPTIONAL { ?country wdt:P36 ?capital. ?capital rdfs:label ?capitalLabel
            FILTER(lang(?capitalLabel) = "en") }
 OPTIONAL { ?country wdt:P38 ?c. ?c wdt:P498 ?code. ?c rdfs:label ?cl
            FILTER(lang(?cl) = "en") BIND(CONCAT(?cl, " (", ?code, ")") AS ?cur) }
 OPTIONAL { ?country wdt:P37 ?lang. ?lang rdfs:label ?langLabel
            FILTER(lang(?langLabel) = "en") }
 OPTIONAL { ?country wdt:P474 ?phone }
 OPTIONAL { ?country p:P2852 ?emSt. ?emSt ps:P2852 ?em.
            ?em rdfs:label ?emNum FILTER(lang(?emNum) = "en")
            OPTIONAL { ?emSt pq:P366|pq:P642 ?use. ?use rdfs:label ?useName
                       FILTER(lang(?useName) = "en")
                       OPTIONAL { ?use schema:description ?useDesc FILTER(lang(?useDesc) = "en") }
                       BIND(IF(BOUND(?useDesc), CONCAT(?useName, "||", ?useDesc), ?useName) AS ?useLabel) }
            BIND(IF(BOUND(?useLabel), CONCAT(?emNum, " = ", ?useLabel), ?emNum) AS ?emLabel) }
 OPTIONAL { ?country wdt:P1622 ?drive. ?drive rdfs:label ?driveLabel
            FILTER(lang(?driveLabel) = "en") }
 OPTIONAL { ?country wdt:P1082 ?pop }
 SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
} GROUP BY ?countryLabel ?iso
"""


def lookup_country(country: str) -> dict:
    """Facts about a country from Wikidata, by English name or ISO code."""
    name = re.sub(r"[^\w .'-]", "", country).strip()
    if not name:
        raise LookupError("Empty country name.")
    if len(name) > 3:
        name = name.title() if name.islower() else name
    query = _COUNTRY_SPARQL % {"q": name, "Q": name.upper()}
    data = get_json(
        "https://query.wikidata.org/sparql", params={"query": query, "format": "json"}
    )
    rows = data.get("results", {}).get("bindings", [])
    if not rows:
        raise LookupError(f"No country found for '{country}'. Use its English name.")
    return {k: v["value"] for k, v in rows[0].items()}


_EU_SPARQL = """
SELECT ?iso ?eu WHERE {
 { ?c rdfs:label "%(q)s"@en } UNION { ?c skos:altLabel "%(q)s"@en }
 UNION { ?c wdt:P1549 "%(q)s"@en } UNION { ?c wdt:P297 "%(Q)s" }
 ?c wdt:P297 ?iso.
 BIND(EXISTS { ?c wdt:P463 ?org VALUES ?org { wd:Q458 wd:Q8932 } } AS ?eu)
} LIMIT 1
"""


def _eu_status(nationality: str) -> str:
    """'eu' (EU/EEA/Swiss), 'non-eu' or '' if unknown, from Wikidata.

    Accepts a country name or a demonym ("Mexico", "Mexican", "ES"), so no
    hand-written list of countries is needed.
    """
    name = re.sub(r"[^\w .'-]", "", nationality or "").strip()
    if not name:
        return ""
    name = name.title() if name.islower() and len(name) > 3 else name
    try:
        data = get_json(
            "https://query.wikidata.org/sparql",
            params={"query": _EU_SPARQL % {"q": name, "Q": name.upper()}, "format": "json"},
        )
        rows = data.get("results", {}).get("bindings", [])
    except Exception:
        return ""
    if not rows:
        return ""
    if rows[0]["iso"]["value"] == "CH" or rows[0]["eu"]["value"] in ("true", "1"):
        return "eu"
    return "non-eu"


def _emergency_lines(raw: str) -> str:
    """'112, 100 = fire, 101 = police, 100 = ambulance' -> one line per number.

    Grouping avoids a small model mixing up which number belongs to which
    service (it once turned a youth helpline into "medical emergencies")."""
    uses = {}
    for part in (p.strip() for p in raw.split(",") if p.strip()):
        number, _, use = part.partition(" = ")
        uses.setdefault(number.strip(), [])
        if use:
            name, _, desc = use.strip().partition("||")
            # A proper name ("Awel") means nothing to the model: add Wikidata's
            # description ("Belgian confidential support for children").
            if desc and name[:1].isupper():
                name = f"{name} ({desc})"
            uses[number.strip()].append(name)
    if not uses:
        return "Emergency numbers: unknown"
    general = [n for n, services in uses.items() if not services]
    emergency_words = re.compile(r"(?i)police|fire|medical|ambulance|emergency|rescue|coast guard")
    services = [n for n, sv in uses.items() if sv and emergency_words.search(" ".join(sv))]
    others = [n for n in uses if n not in general and n not in services]
    # The general number first: a small model tends to drop the last lines.
    lines = ["Emergency numbers (mention ALL of them, exactly as written, in this order):"]
    lines += [f"- {n}: general emergency number" for n in general]
    lines += [f"- {n}: {', '.join(uses[n])}" for n in services]
    if others:
        lines.append("Other helplines (not emergency services):")
        lines += [f"- {n}: {', '.join(uses[n])}" for n in others]
    lines.append("For a specific emergency, give the number whose service matches it "
                 "(medical -> medical services or the general number) and the general number.")
    return "\n".join(lines)


def _address(tags: dict) -> str:
    street = " ".join(
        part for part in (tags.get("addr:street"), tags.get("addr:housenumber")) if part
    )
    city = tags.get("addr:city", "")
    return ", ".join(part for part in (street, city) if part)


# ---------------------------------------------------------------------------
# Reading web pages
# ---------------------------------------------------------------------------


class _TextExtractor(HTMLParser):
    """Collect the visible text of an HTML page."""

    _SKIP = {"script", "style", "nav", "footer", "header", "noscript", "svg", "form"}

    def __init__(self):
        super().__init__()
        self.parts = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if not self._skip_depth:
            text = data.strip()
            if text:
                self.parts.append(text)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    text = " ".join(parser.parts)
    return re.sub(r"\s{2,}", " ", text)


# Hints that a domain belongs to a government or official body.
OFFICIAL_HINTS = (
    ".gov", "gov.", ".gob.", ".gouv.", ".gv.", "europa.eu", "belgium.be",
    "overheid", "government", "admin.ch", "bund.de", "regierung", "gencat",
    "comune.", "ayuntamiento", "ajuntament", "stad.", "city.", "gemeente",
    "kommune", "municipality", "migri", "migrationsverket", "ind.nl",
    "service-public", "consulat", "embassy", "embajada", "agency", "ibz.be",
    "vlaanderen.be", "wallonie.be", "brussels.be", "exteriores", "extranjeria",
)


def _web_search(query: str) -> list:
    """Search the web, trying several engines; results are cached."""
    from ddgs import DDGS  # imported lazily: slow import

    for backend in ("auto", "bing", "duckduckgo"):
        try:
            results = cached_call(
                f"search:{backend}:{query}",
                lambda: DDGS().text(query, max_results=10, region="us-en", backend=backend),
            )
        except Exception:  # the library raises several error types
            continue
        results = [r for r in results or [] if str(r.get("href", "")).startswith("http")]
        if results:
            return results
    return []


def _is_official(url: str) -> bool:
    host = urlparse(url).netloc.lower()
    return any(hint in host for hint in OFFICIAL_HINTS)

_STATUS_WORDS = {
    "non-eu": ("non-eu", "third-country", "residence permit", "visa", "annex",
               "more than 90 days", "student", "a card"),
    "eu": ("eu citizen", "european union", "registration certificate", "eu national",
           "eu/eea", "e card", "annex 19"),
    "": ("register", "registration", "arriv", "documents", "passport"),
}


def _best_page(results: list, status: str):
    """(url, text) of the page that best matches the user's situation."""
    words = _STATUS_WORDS.get(status, ()) + _STATUS_WORDS[""]
    best, best_score = None, float("-inf")
    for rank, r in enumerate(results):
        try:
            text = html_to_text(get_text(r["href"]))
        except Exception:
            continue
        if len(text) < 300:
            continue
        low = text[:6000].lower()
        score = sum(low.count(w) for w in words)
        score -= 3 * low.count("change of address")
        score += 3 if _is_official(r["href"]) else 0
        score -= rank  # search order is a weak relevance signal too
        if score > best_score:
            best, best_score = (r["href"], text), score
    return best


# ---------------------------------------------------------------------------
# Wikivoyage / Wikipedia
# ---------------------------------------------------------------------------

GUIDE_TOPICS = {
    "overview": ["__intro__", "Understand"],
    "history_and_curiosities": ["Understand", "History", "Culture", "See"],
    "getting_around": ["Get around", "Get in"],
    "things_to_do": ["See", "Do"],
    "food_and_drink": ["Eat", "Drink"],
    "safety_and_health": ["Stay safe", "Stay healthy"],
    "local_customs": ["Respect", "Cope", "Talk"],
    "climate": ["Climate", "Understand"],
    "work_and_study": ["Work", "Learn"],
    "shopping": ["Buy"],
}


def _wiki_extract(site: str, title: str):
    data = get_json(
        f"https://{site}/w/api.php",
        params={
            "action": "query",
            "prop": "extracts",
            "explaintext": 1,
            "titles": title,
            "redirects": 1,
            "format": "json",
        },
    )
    pages = data.get("query", {}).get("pages", {})
    for page in pages.values():
        if "extract" in page and page["extract"].strip():
            return page["title"], page["extract"]
    return None, None


def _split_sections(text: str) -> dict:
    """Split a MediaWiki plain-text extract into {heading: body}."""
    sections = {"__intro__": []}
    current = "__intro__"
    for line in text.splitlines():
        match = re.match(r"^(=+)\s*(.+?)\s*=+$", line)
        if match:
            if len(match.group(1)) == 2:  # top-level heading only
                current = match.group(2)
                sections.setdefault(current, [])
            continue
        if line.strip():
            sections.setdefault(current, []).append(line.strip())
    return {k: "\n".join(v) for k, v in sections.items() if v}


# ---------------------------------------------------------------------------
# The toolbox the agent uses
# ---------------------------------------------------------------------------


_EMPTY_VALUES = {"", "none", "null", "unknown", "not specified", "n/a", "-", "..."}


class ToolBox:
    """Holds the tools and their JSON schemas for Ollama tool calling."""

    def __init__(self, memory: Memory):
        self.memory = memory
        # Structured results the UI can show (e.g. places on a map).
        self.last_places = []

    # ----- places --------------------------------------------------------
    def find_places(self, category: str, location: str, limit: int = 5, cuisine: str = "") -> str:
        category = category.strip().lower().replace(" ", "_")
        if category not in PLACE_CATEGORIES:
            return (
                f"Unknown category '{category}'. Use one of: "
                + ", ".join(PLACE_CATEGORIES)
            )
        # At least 3: the user gets a choice and the map is useful.
        limit = max(3, min(int(limit or 5), 10))
        centre = geocode(location)
        filters, radius = PLACE_CATEGORIES[category]
        lat, lon = centre["lat"], centre["lon"]
        cuisine = re.sub(r"[^a-z_ ]", "", str(cuisine or "").lower()).strip().replace(" ", "_")
        note = ""
        if cuisine and category in ("restaurant", "cafe", "fast_food"):
            filters, radius = _cuisine_filters(cuisine), 3000
        elif cuisine:
            cuisine = ""
        body = "".join(
            f"nwr{f}(around:{radius},{lat},{lon});" for f in filters
        )
        try:
            elements = _overpass(f"[out:json][timeout:25];({body});out center 60;")
            if cuisine and not any(e.get("tags", {}).get("name") for e in elements):
                note = (f"(No place tagged '{cuisine}' in OpenStreetMap near here; "
                        f"these are general {category} places. Say so to the user.)\n")
                filters, radius = PLACE_CATEGORIES[category]
                body = "".join(f"nwr{f}(around:{radius},{lat},{lon});" for f in filters)
                elements = _overpass(f"[out:json][timeout:25];({body});out center 60;")
        except FetchError:
            elements = _nominatim_places(category, location)
            if not elements:
                return ("The OpenStreetMap servers are overloaded right now, so no places "
                        "could be loaded. Tell the user to try again in a minute (this is "
                        "not proof that there are none).")

        places = []
        for el in elements:
            tags = el.get("tags", {})
            name = tags.get("name")
            if not name:
                continue
            plat = el.get("lat") or el.get("center", {}).get("lat")
            plon = el.get("lon") or el.get("center", {}).get("lon")
            if plat is None or plon is None:
                continue
            places.append({
                "name": name,
                "distance_m": _distance_m(lat, lon, plat, plon),
                "address": _address(tags) or el.get("address", ""),
                "opening_hours": _readable_hours(tags.get("opening_hours", "")),
                "cuisine": tags.get("cuisine", "").replace(";", ", ").replace("_", " "),
                "website": tags.get("website") or tags.get("contact:website", ""),
                "lat": plat,
                "lon": plon,
                "category": category,
            })
        places.sort(key=lambda p: p["distance_m"])
        # The same shop can be mapped twice (node + building): de-duplicate.
        unique, seen = [], set()
        for place in places:
            if place["name"].lower() not in seen:
                seen.add(place["name"].lower())
                unique.append(place)
        unique = unique[:limit]
        self.last_places = unique

        if not unique:
            return (
                f"No {category} found within {radius / 1000:.1f} km of {centre['name']} "
                "in OpenStreetMap. Try a broader location."
            )
        what = f"{cuisine.replace('_', ' ')} {category}" if cuisine and not note else category
        lines = [f"{note}{what} near {centre['name']} (source: OpenStreetMap). "
                 "Copy names, addresses and opening hours exactly as written:"]
        for p in unique:
            line = f"- {p['name']} - {p['distance_m']} m away"
            if p["cuisine"]:
                line += f" ({p['cuisine']})"
            if p["address"]:
                line += f", {p['address']}"
            if p["opening_hours"]:
                line += f", open {p['opening_hours']}"
            if p["website"]:
                line += f", {p['website']}"
            lines.append(line)
        return "\n".join(lines)

    # ----- country ------------------------------------------------------
    def country_facts(self, country: str) -> str:
        facts = lookup_country(country)
        population = facts.get("population", "")
        if population:
            population = f"{int(float(population)):,}"
        return "\n".join([
            f"Country: {facts.get('countryLabel')} (ISO code {facts.get('iso')})",
            f"Capital: {facts.get('capitals')}",
            f"Population: {population}",
            f"Official languages: {facts.get('languages')}",
            f"Currency: {facts.get('currencies')}",
            f"Phone prefix: {facts.get('phones')}",
            _emergency_lines(facts.get("emergency", "")),
            f"Driving side: {facts.get('driving')}",
            "(source: Wikidata)",
        ])

    # ----- city guide ---------------------------------------------------
    def local_guide(self, city: str, topic: str = "overview") -> str:
        topic = topic.strip().lower().replace(" ", "_")
        wanted = GUIDE_TOPICS.get(topic, GUIDE_TOPICS["overview"])
        fallback = None
        for site in ("en.wikivoyage.org", "en.wikipedia.org"):
            title, text = _wiki_extract(site, city)
            if not text:
                continue
            sections = _split_sections(text)
            url = f"https://{site}/wiki/{title.replace(' ', '_')}"
            chosen = [
                f"[{name if name != '__intro__' else 'Introduction'}]\n{sections[name]}"
                for name in wanted
                if name in sections
            ]
            if chosen:
                return f"{title} - {topic} (source: {url})\n\n" + "\n\n".join(chosen)
            if fallback is None:
                intro = sections.get("__intro__", text[:1500])
                fallback = (
                    f"{title} (source: {url}). The guide has no '{topic}' "
                    f"section; general introduction:\n\n{intro}"
                )
        return fallback or f"No guide found for '{city}'. Try the city name in English."

    # ----- paperwork / official information -----------------------------
    def search_official(self, question: str = "", country: str = "", city: str = "") -> str:
        question = question or "register as a new resident"
        # The model often forgets the user's nationality (or assumes "EU
        # citizen"), but the rules depend on it, so the tool uses memory.
        profile = self.memory.profile()
        # It also forgets the country: take it from memory, or search with
        # the city alone.
        country = country or profile.get("destination_country", "")
        city = city or profile.get("destination_city", "")
        if not country and not city:
            return "Error: give the country (and city) where the user lives."
        nationality = profile.get("nationality") or profile.get("origin_country", "")
        if nationality:
            question = re.sub(
                r"\b(as )?(an? )?(EU|European)( Union)?( citizens?)?\b", "",
                question, flags=re.IGNORECASE,
            )
        status = _eu_status(nationality)
        who = {
            "eu": "EU citizen",
            "non-eu": "non-EU national residence permit",
        }.get(status, "foreigner")
        question = " ".join(question.split())
        # Search engines rate-limit or return nothing at random: try a few
        # simpler query variants before giving up. "Register at the town hall"
        # alone finds change-of-address pages for people who already live
        # there, so one variant asks for the newcomer procedure explicitly.
        variants = [
            f"{question} {city} {country} {who}",
            f"{country} {who} register municipality after arrival" if status else "",
            f"{question} {country} {who}",
            f"{question} {city} {country}",
        ]
        query, results = variants[0], []
        for query in dict.fromkeys(" ".join(v.split()) for v in variants if v):
            results = _web_search(query)
            if results:
                break
        if not results:
            return "Web search is not available right now. Suggest the official city or government website."
        results.sort(key=lambda r: not _is_official(r.get("href", "")))
        lines = []
        if status == "non-eu":
            lines.append(
                f"USER STATUS: {nationality} = NON-EU national arriving from abroad. "
                "Only give steps for non-EU nationals (visa / residence permit, first "
                "registration). Ignore parts meant only for EU citizens or for people "
                "who already live in the country (change of address)."
            )
        elif status == "eu":
            lines.append(
                f"USER STATUS: {nationality} = EU/EEA citizen arriving from abroad: "
                "no visa needed. Give the steps for EU citizens' first registration."
            )
        lines.append(f"Search results for '{query}' (official sources first):")
        for r in results[:5]:
            tag = "[OFFICIAL] " if _is_official(r.get("href", "")) else ""
            lines.append(f"- {tag}{r.get('title')}\n  {r.get('href')}\n  {r.get('body')}")

        # Small models rarely chain a second tool call, so read the most
        # relevant page right away and give its text with the results.
        best = _best_page(results[:5], status)
        if best:
            lines.append(f"\nText of the most relevant page ({best[0]}):\n{best[1][:2200]}")
        lines.append(
            "\nAnswer with numbered concrete steps taken from the text above (where to "
            "go, deadline, documents, what happens next) that apply to this user, then "
            "the source link (an [OFFICIAL] one if there is one). Do not just tell the "
            "user to visit a website."
        )
        return "\n".join(lines)

    def read_webpage(self, url: str) -> str:
        url = str(url).strip()
        if urlparse(url).scheme not in ("http", "https"):
            return "Only http(s) links can be read."
        if not _is_public_host(urlparse(url).hostname or ""):
            return "Only public websites can be read (not this computer or the local network)."
        html = get_text(url)
        text = html_to_text(html)
        if not text:
            return "The page has no readable text."
        return f"Text of {url}:\n{text[:3000]}"

    # ----- practical data ------------------------------------------------
    def public_holidays(self, country_code: str) -> str:
        code = country_code.strip().upper()
        if len(code) != 2:
            code = lookup_country(country_code)["iso"]
        today = date.today()
        holidays = []
        for year in (today.year, today.year + 1):
            holidays += get_json(
                f"https://date.nager.at/api/v3/PublicHolidays/{year}/{code}"
            ) or []
        upcoming = [h for h in holidays if h["date"] >= today.isoformat()][:8]
        if not upcoming:
            return f"No holiday data for {code}."
        lines = [f"Upcoming public holidays in {code} (source: date.nager.at). Use these "
                 "names; do not add other names or explanations:"]
        for h in upcoming:
            day = date.fromisoformat(h["date"]).strftime("%a %d %b %Y")
            scope = "" if h.get("global", True) else " (only in some regions)"
            local = f" - local name: {h['localName']}" if h["localName"] != h["name"] else ""
            lines.append(f"- {day}: {h['name']}{local}{scope}")
        return "\n".join(lines)

    def weather_forecast(self, city: str) -> str:
        place = geocode(city)
        data = get_json(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["lat"],
                "longitude": place["lon"],
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
                "timezone": "auto",
                "forecast_days": 5,
            },
        )
        daily = data["daily"]
        lines = [f"5-day forecast for {place['name']} (source: open-meteo.com):"]
        for day, tmax, tmin, rain in zip(
            daily["time"],
            daily["temperature_2m_max"],
            daily["temperature_2m_min"],
            daily["precipitation_sum"],
        ):
            lines.append(f"- {day}: {tmin}°C to {tmax}°C, rain {rain} mm")
        return "\n".join(lines)

    def convert_currency(self, amount: float, from_currency: str, to_currency: str) -> str:
        src, dst = str(from_currency).strip().upper(), str(to_currency).strip().upper()
        try:
            amount = float(amount)
        except (TypeError, ValueError):
            return "The amount must be a number."
        if amount <= 0:
            return "The amount must be a positive number."
        if not (re.fullmatch(r"[A-Z]{3}", src) and re.fullmatch(r"[A-Z]{3}", dst)):
            return "Use 3-letter currency codes, e.g. EUR, USD, MXN."
        try:
            data = get_json(
                "https://api.frankfurter.dev/v1/latest",
                params={"base": src, "symbols": dst},
            )
        except FetchError:
            return (f"No exchange rate for {src} to {dst}: the European Central Bank "
                    "source only covers about 30 major currencies.")
        rate = data["rates"][dst]
        return (
            f"{amount} {src} = {float(amount) * rate:.2f} {dst} "
            f"(rate {rate}, {data['date']}, source: European Central Bank via frankfurter.dev)"
        )

    # ----- memory ---------------------------------------------------------
    def remember(self, facts=None, key: str = "", value: str = "") -> str:
        # Small models make one tool call per turn, so all the facts of a
        # message come in one call: facts={"nationality": "Spanish", ...}.
        # key/value (one fact) is still accepted.
        if isinstance(facts, str):
            try:
                facts = json.loads(facts)
            except json.JSONDecodeError:
                facts = None
        if isinstance(facts, list):  # [{"key": ..., "value": ...}, ...]
            facts = {f.get("key", ""): f.get("value", "") for f in facts if isinstance(f, dict)}
        items = list(facts.items()) if isinstance(facts, dict) else []
        if key or value:
            items.append((key, value))
        # The model sometimes fills unknown facts with None or "not specified".
        items = [(k, v) for k, v in items if v is not None
                 and str(v).strip().lower() not in _EMPTY_VALUES
                 and not str(v).strip().startswith("<")]
        if not items:
            return "Error: nothing to save. Use facts={\"fact_name\": \"value\"}."
        return "\n".join(self._remember_one(k, v) for k, v in items)

    def _remember_one(self, key, value) -> str:
        key = str(key).strip().lower().replace(" ", "_").replace("-", "_")
        value = str(value).strip()
        if key == "name":  # "im panchito" -> "panchito"
            value = re.sub(r"(?i)^(i'?m|i am|my name is|soy|me llamo)\s+", "", value).strip()
        problem = safe_memory_value(key, value)
        return problem or self.memory.remember(key, value)

    def forget(self, key: str) -> str:
        return self.memory.forget(key)

    def add_task(self, title: str, deadline: str = "") -> str:
        title = str(title).strip()
        if len(title) > 100 or safe_memory_value("task", title):
            return "Not added: a task must be a short moving or paperwork step."
        return self.memory.add_task(title, deadline)

    def complete_task(self, task_id: int) -> str:
        return self.memory.set_task_status(task_id, "done")

    def list_tasks(self) -> str:
        tasks = self.memory.tasks()
        if not tasks:
            return "The checklist is empty."
        return "\n".join(
            f"#{t['id']} [{'x' if t['status'] == 'done' else ' '}] {t['title']}"
            + (f" (deadline {t['deadline']})" if t["deadline"] else "")
            for t in tasks
        )

    # ----- schemas ----------------------------------------------------------
    def functions(self) -> dict:
        return {
            name: getattr(self, name)
            for name in (
                "find_places", "country_facts", "local_guide", "search_official",
                "read_webpage", "public_holidays", "weather_forecast",
                "convert_currency", "remember", "forget", "add_task",
                "complete_task", "list_tasks",
            )
        }

    def schemas(self) -> list:
        def tool(name, description, properties, required):
            return {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                    },
                },
            }

        s = {"type": "string"}
        return [
            tool(
                "find_places",
                "Find real nearby places (supermarket, pharmacy, town hall, doctor...) "
                "around a city, neighbourhood or address, using OpenStreetMap.",
                {
                    "category": {**s, "enum": list(PLACE_CATEGORIES)},
                    "location": {**s, "description": "City, neighbourhood or address, e.g. 'Mechelen, Belgium'"},
                    "limit": {"type": "integer", "description": "How many places (3 to 10)"},
                    "cuisine": {**s, "description": "Optional, only for restaurant, cafe or "
                                "fast_food: kind of food in English as in OpenStreetMap, e.g. "
                                "burger, pizza, mexican, sushi, kebab, vegetarian, vegan, halal"},
                },
                ["category", "location"],
            ),
            tool(
                "country_facts",
                "Basic facts about a country: EMERGENCY phone numbers (police, ambulance, "
                "fire), official languages, currency, phone prefix, driving side.",
                {"country": {**s, "description": "Country name in English or ISO code"}},
                ["country"],
            ),
            tool(
                "local_guide",
                "Travel-guide knowledge about a city: overview, history and curiosities, "
                "getting around, food, safety, local customs, climate, work and study.",
                {
                    "city": {**s, "description": "City name in English"},
                    "topic": {**s, "enum": list(GUIDE_TOPICS)},
                },
                ["city", "topic"],
            ),
            tool(
                "search_official",
                "Search the web for paperwork and official procedures (residence "
                "registration, visa, tax number, health insurance, bank account, "
                "driving licence exchange...). Returns links, official sites first.",
                {
                    "question": {**s, "description": "The procedure, e.g. 'register address as EU citizen'"},
                    "country": s,
                    "city": s,
                },
                ["question", "country"],
            ),
            tool(
                "read_webpage",
                "Read the text of a web page, e.g. an official page found with search_official.",
                {"url": s},
                ["url"],
            ),
            tool(
                "public_holidays",
                "Upcoming public holidays of a country (when shops and offices close).",
                {"country_code": {**s, "description": "2-letter ISO code like BE, or country name"}},
                ["country_code"],
            ),
            tool(
                "weather_forecast",
                "5-day weather forecast for a city.",
                {"city": s},
                ["city"],
            ),
            tool(
                "convert_currency",
                "Convert money between currencies with today's rate.",
                {
                    "amount": {"type": "number"},
                    "from_currency": {**s, "description": "ISO code, e.g. EUR"},
                    "to_currency": {**s, "description": "ISO code, e.g. MXN"},
                },
                ["amount", "from_currency", "to_currency"],
            ),
            tool(
                "remember",
                "Save lasting facts about the user in long-term memory. Put ALL the "
                "facts of the message in one call.",
                {"facts": {"type": "object", "description":
                           "fact name -> value, e.g. {'name': 'Ana', 'nationality': "
                           "'Spanish', 'destination_city': 'Mechelen', 'diet': 'vegan'}"}},
                ["facts"],
            ),
            tool(
                "forget",
                "Delete a fact from long-term memory.",
                {"key": s},
                ["key"],
            ),
            tool(
                "add_task",
                "Add a step to the user's moving checklist, e.g. 'Register at the town hall'.",
                {"title": s, "deadline": {**s, "description": "Optional date YYYY-MM-DD"}},
                ["title"],
            ),
            tool(
                "complete_task",
                "Mark a checklist task as done, by its number.",
                {"task_id": {"type": "integer"}},
                ["task_id"],
            ),
            tool(
                "list_tasks",
                "Show the user's whole moving checklist.",
                {},
                [],
            ),
        ]
