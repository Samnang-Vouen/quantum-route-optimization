"""The frame player: one HTML page with a Leaflet map, controls and a side panel.

The page is in player_page/: player.html (layout), player.css (styles) and
player.js (map and controls). build_html puts them together with the data.

build_html(player) takes a dict:
    title   algorithm name
    how     one sentence on how it works
    places  {province: [lat, lon]}
    labels  provinces whose name is always shown
    frames  list of frames (below)
    tree    optional [[lat, lon, lat, lon], ...], drawn piece by piece
    roads   optional [[[lat, lon], ...], ...], round trips along real roads
    legs    optional {"A|B": [[lat, lon], ...]}, the road between two provinces

Each frame is a dict:
    cap     caption
    lines   list of lines (below)
    nodes   highlighted provinces
    stats   [[label, value], ...]
    bars    optional [[label, value from 0 to 1, style], ...]

Each line has a "style" and one of
    route   province names in order: along the legs if the player has them,
            otherwise straight. With grow, the line is drawn moving forward from
            that stop (0 = from the beginning) and provinces light up on the way
    coords  [[lat, lon], ...]
    tree    how many pieces of the player's tree to show
    road    number of one of the player's roads. share (0 to 1) is how much of it
            to draw, half from each end, so it grows out of the start
and optionally weight, opacity, tip, and offset (degrees sideways, so that
routes on the same road stay visible).
"""
import json
from pathlib import Path

LEAFLET_JS = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
LEAFLET_CSS = "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"

# Width and dash differ too, so that colour is never the only difference.
STYLES = {
    "current": {"color": "#f58a07", "weight": 4},
    "best": {"color": "#117a43", "weight": 9, "opacity": 0.75},
    "explored": {"color": "#59616b", "weight": 2, "opacity": 0.7},
    "frontier": {"color": "#e0b000", "weight": 4, "dashArray": "7 7"},
    "path": {"color": "#d7261e", "weight": 6},
    "partial": {"color": "#7b3fb5", "weight": 5},
    "grover": {"color": "#4fb3f6", "weight": 4},
    "qaoa": {"color": "#1546b8", "weight": 4},
}

PAGE_DIR = Path(__file__).with_name("player_page")


def _read(name):
    return (PAGE_DIR / name).read_text(encoding="utf-8")


def build_html(player):
    """Return the player as one HTML page.

    st.iframe needs a single HTML string, so the page's CSS and JavaScript are put
    inside it here. The files are read on every call, so edits show on the next
    page run.
    """
    if not player["frames"]:
        raise ValueError("The player needs at least one frame")

    def for_script(value):
        # "</" would end the script tag early
        return json.dumps(value, allow_nan=False).replace("</", "<\\/")

    page = _read("player.html")
    page = page.replace("__PAGE_CSS__", _read("player.css")).replace("__PAGE_JS__", _read("player.js"))
    page = page.replace("__LEAFLET_CSS__", LEAFLET_CSS).replace("__LEAFLET_JS__", LEAFLET_JS)
    page = page.replace("__STYLES__", for_script(STYLES))
    return page.replace("__DATA__", for_script(player))  # last: the data is never searched
