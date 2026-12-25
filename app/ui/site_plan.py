"""Isometric, clickable site plan of the district as an inline SVG component."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from html import escape
from itertools import product

import streamlit as st

from waterwise.data.district import ZONE_BY_ID, ZONES, MapShape, Zone

SCALE = 52.0
#: Screen offsets of one unit along x and y, and of one unit of height.
_ACROSS, _DOWN, _UP = 0.866 * SCALE, 0.47 * SCALE, 0.86 * SCALE
PLATE = MapShape(0.0, 0.0, 11.2, 8.0)

Point = tuple[float, float]

SHORT_NAMES: dict[str, str] = {
    "HTL-GR": "Guest rooms",
    "HTL-PD": "Podium",
    "RSA-AP": "Tower A",
    "RSB-AP": "Tower B",
    "SCH-BL": "School",
    "MAL-RT": "Mall",
    "MAL-CP": "Cooling plant",
    "IRR-Z1": "Gardens",
    "IRR-Z2": "Park",
    "IRR-Z3": "Sports field",
}
#: Position of each label on its zone: share of the width and depth, and extra height.
_LABEL_SPOT: dict[str, tuple[float, float, float]] = {"HTL-PD": (0.92, 1.0, 0.0), "MAL-RT": (0.45, 0.5, 0.0)}

#: Small icons in a box of 16 by 16.
ICONS: dict[str, str] = {
    "check": '<path d="M4.2 8.4l2.5 2.6 5.1-5.6"/>',
    "info": '<path d="M8 7.4v3.8M8 4.7v.1"/>',
    "wrench": '<path d="M4.6 11.4l4-4M8.3 5.4a2.3 2.3 0 0 1 3-1.6L9.9 5.2l.9.9 1.4-1.4a2.3 2.3 0 0 1-3.2 2.7"/>',
    "drop": '<path d="M8 3.6c1.9 2.3 2.9 3.8 2.9 5.2a2.9 2.9 0 0 1-5.8 0C5.1 7.4 6.100 5.900 8 3.600z"/>',
    "signal": '<path d="M4 12L12 4M5 8.300a4.200 4.200 0 0 1 1.700-1.600M9.900 7a4.200 4.200 0 0 1 1.100 1.300"/>',
    "clock": '<circle cx="8" cy="8" r="4.600"/><path d="M8 5.400v2.800l1.900 1.100"/>',
    "group": '<circle cx="8" cy="5" r="1.500"/><circle cx="4.900" cy="10.600" r="1.500"/><circle cx="11.100" cy="10.600" r="1.500"/>'
    '<path d="M7.200 6.500L5.700 9.200M8.800 6.500l1.500 2.700M6.600 10.600h2.800"/>',
    "faucet": '<path d="M4 6.200h5.400a1.900 1.900 0 0 1 1.900 1.900v.9M6.700 6.200V4.300M5.200 4.300h3M4 4.900v2.600M11.300 11.200v.9"/>',
}


@dataclass(frozen=True)
class ZoneMark:
    """How one zone is drawn."""

    zone_id: str
    #: CSS color of the faces and of the dot in the label.
    color: str
    icon: str
    #: Second line of the label, for example "+10,300 L/day". Empty for a label with one line.
    value: str
    #: Heading and lines of the tooltip.
    headline: str
    details: tuple[tuple[str, str], ...]
    #: Share of the color in the faces (0 to 100).
    strength: int = 34


def project(x: float, y: float, z: float = 0.0) -> Point:
    """Isometric projection of a point on the site plan."""
    return (x - y) * _ACROSS, (x + y) * _DOWN - z * _UP


def _points(points: list[Point]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def _polygon(name: str, points: list[Point]) -> str:
    return f'<polygon class="{name}" points="{_points(points)}"/>'


def _line(name: str, points: list[Point]) -> str:
    return f'<polyline class="{name}" points="{_points(points)}"/>'


def _flat(s: MapShape, z: float, inset: float = 0.0) -> list[Point]:
    x0, x1, y0, y1 = s.x + inset, s.x + s.width - inset, s.y + inset, s.y + s.depth - inset
    return [project(x0, y0, z), project(x1, y0, z), project(x1, y1, z), project(x0, y1, z)]


def _box(s: MapShape, floors: int, bays: tuple[int, int]) -> str:
    """A block with a roof, two visible faces and rows of windows."""
    x0, x1, y0, y1 = s.x, s.x + s.width, s.y, s.y + s.depth
    low, high = s.base, s.base + s.height
    front = [project(x0, y1, low), project(x1, y1, low), project(x1, y1, high), project(x0, y1, high)]
    side = [project(x1, y1, low), project(x1, y0, low), project(x1, y0, high), project(x1, y1, high)]
    parts = [_polygon("face front", front), _polygon("face side", side), _polygon("face roof", _flat(s, high))]
    if floors:
        parts.append(_polygon("parapet", _flat(s, high, 0.12)))
        rows = [low + s.height * (k + 0.28) / floors for k in range(floors)]
        tall = 0.46 * s.height / floors
        for z, i in product(rows, range(bays[0])):
            a, b = x0 + s.width * (i + 0.24) / bays[0], x0 + s.width * (i + 0.76) / bays[0]
            parts.append(
                _polygon(
                    "window", [project(a, y1, z), project(b, y1, z), project(b, y1, z + tall), project(a, y1, z + tall)]
                )
            )
        for z, i in product(rows, range(bays[1])):
            a, b = y1 - s.depth * (i + 0.24) / bays[1], y1 - s.depth * (i + 0.76) / bays[1]
            parts.append(
                _polygon(
                    "window", [project(x1, a, z), project(x1, b, z), project(x1, b, z + tall), project(x1, a, z + tall)]
                )
            )
    return "".join(parts)


def _ellipse(name: str, x: float, y: float, z: float, radius: float) -> str:
    cx, cy = project(x, y, z)
    return (
        f'<ellipse class="{name}" cx="{cx:.1f}" cy="{cy:.1f}" rx="{radius * _ACROSS * 1.41:.1f}" '
        f'ry="{radius * _DOWN * 1.41:.1f}"/>'
    )


def _tree(x: float, y: float, size: float = 1.0) -> str:
    cx, cy = project(x, y)
    r = 9.0 * size
    return (
        f'<ellipse class="shadow" cx="{cx + 3:.1f}" cy="{cy:.1f}" rx="{r * 0.9:.1f}" ry="{r * 0.36:.1f}"/>'
        f'<line class="trunk" x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx:.1f}" y2="{cy - r:.1f}"/>'
        f'<circle class="crown" cx="{cx:.1f}" cy="{cy - 1.6 * r:.1f}" r="{r:.1f}"/>'
    )


def _lawn(zone: Zone, s: MapShape) -> str:
    parts = [_polygon("lawn", _flat(s, 0.0))]
    stripes = max(int(s.width / 0.42), 2)
    for k in range(0, stripes, 2):
        a, b = s.x + s.width * k / stripes, s.x + s.width * (k + 1) / stripes
        strip = [project(a, s.y), project(b, s.y), project(b, s.y + s.depth), project(a, s.y + s.depth)]
        parts.append(_polygon("stripe", strip))
    if zone.zone_id == "IRR-Z3":
        middle, center = s.x + s.width / 2, s.y + s.depth / 2
        parts.append(_polygon("marking", _flat(s, 0.0, 0.16)))
        parts.append(_line("marking", [project(middle, s.y + 0.16), project(middle, s.y + s.depth - 0.16)]))
        parts.append(_ellipse("marking", middle, center, 0.0, 0.28))
    else:
        spots = [(0.07, 0.2), (0.2, 0.78), (0.8, 0.2), (0.93, 0.72)]
        if zone.zone_id == "IRR-Z2":
            spots += [(0.32, 0.25), (0.42, 0.85), (0.62, 0.8), (0.67, 0.18)]
        for i, (u, v) in enumerate(sorted(spots, key=lambda p: p[0] * s.width + p[1] * s.depth)):
            parts.append(_tree(s.x + u * s.width, s.y + v * s.depth, 0.8 + 0.25 * (i % 3) / 2))
    return "".join(parts)


def _body(zone: Zone) -> str:
    s = zone.shape
    assert s is not None
    if zone.is_irrigation:
        return _lawn(zone, s)
    floors, bays = {
        "HTL-GR": (7, (6, 3)),
        "HTL-PD": (2, (9, 6)),
        "RSA-AP": (12, (4, 4)),
        "RSB-AP": (9, (4, 4)),
        "SCH-BL": (2, (8, 6)),
        "MAL-RT": (1, (6, 5)),
        "MAL-CP": (0, (0, 0)),
    }[zone.zone_id]
    body = _box(s, floors, bays)
    if zone.kind == "cooling":
        top = s.base + s.height
        for k in range(3):
            y = s.y + s.depth * (k + 0.5) / 3
            body += _ellipse("fan", s.x + s.width / 2, y, top, 0.2) + _ellipse("hub", s.x + s.width / 2, y, top, 0.06)
    return body


def _label(zone: Zone, mark: ZoneMark, size: float) -> str:
    s = zone.shape
    assert s is not None
    u, v, lift = _LABEL_SPOT.get(zone.zone_id, (0.5, 0.5, 0.0))
    anchor_x, anchor_y = project(s.x + u * s.width, s.y + v * s.depth, s.base + s.height + lift)
    x = y = 0.0
    name = SHORT_NAMES[zone.zone_id]
    width = 33 + 6.7 * max(len(name), 0.92 * len(mark.value))
    height, stem = 34 if mark.value else 23, 10 if zone.is_irrigation else 14
    left, top = x - width / 2, y - stem - height
    return (
        f'<g class="label" transform="translate({anchor_x:.1f} {anchor_y:.1f}) scale({size})"><line class="stem" x1="{x:.1f}" y1="{y:.1f}" x2="{x:.1f}" y2="{y - stem:.1f}"/>'
        f'<rect class="pill" x="{left:.1f}" y="{top:.1f}" width="{width:.1f}" height="{height}" rx="8"/>'
        f'<circle class="dot" cx="{left + 14:.1f}" cy="{top + height / 2:.1f}" r="8"/>'
        f'<g class="icon" transform="translate({left + 6:.1f} {top + height / 2 - 8:.1f})">{ICONS[mark.icon]}</g>'
        f'<text class="name" x="{left + 27:.1f}" y="{top + (14.5 if mark.value else 15.6):.1f}">{escape(name)}</text>'
        f'<text class="value" x="{left + 27:.1f}" y="{top + 27.5:.1f}">{escape(mark.value)}</text></g>'
    )


def _ground() -> str:
    """Base plate with two crossing roads."""
    edge = 0.16
    p = PLATE
    low = [project(p.x, p.y + p.depth, -edge), project(p.x + p.width, p.y + p.depth, -edge)]
    parts = [
        _polygon("plate-front", [*low, project(p.x + p.width, p.y + p.depth), project(p.x, p.y + p.depth)]),
        _polygon(
            "plate-side",
            [
                project(p.x + p.width, p.y + p.depth, -edge),
                project(p.x + p.width, p.y, -edge),
                project(p.x + p.width, p.y),
                project(p.x + p.width, p.y + p.depth),
            ],
        ),
        _polygon("plate", _flat(p, 0.0)),
        _polygon("road", _flat(MapShape(4.32, 0.0, 0.66, p.depth), 0.0)),
        _polygon("road", _flat(MapShape(0.0, 4.55, p.width, 0.66), 0.0)),
        _line("lane", [project(4.65, 0.15), project(4.65, 4.4)]),
        _line("lane", [project(4.65, 5.35), project(4.65, 7.85)]),
        _line("lane", [project(0.15, 4.88), project(4.2, 4.88)]),
        _line("lane", [project(5.1, 4.88), project(11.05, 4.88)]),
    ]
    return f'<g class="ground" aria-hidden="true">{"".join(parts)}</g>'


def build_svg(marks: dict[str, ZoneMark], *, label_size: float = 1.0, labels_for: set[str] | None = None) -> str:
    """Return the complete site plan. Every zone is a button for mouse and keyboard.

    Args:
        marks: Color and texts of each zone.
        label_size: Scale of the labels. Small plans need larger labels to stay readable.
        labels_for: Zones with a label. The default is all of them.
    """
    order = sorted(
        (z for z in ZONES if z.shape is not None),
        key=lambda z: (
            z.shape.x + z.shape.y + 0.5 * (z.shape.width + z.shape.depth) if z.shape.base == 0 else 99,
            z.zone_id,
        ),
    )
    # A tower stands on its podium, so it has to be drawn right after it.
    podium = next(i for i, z in enumerate(order) if z.zone_id == "HTL-PD")
    tower = next(i for i, z in enumerate(order) if z.zone_id == "HTL-GR")
    order.insert(podium + 1, order.pop(tower))

    bodies, labels = [], []
    for zone in order:
        mark = marks[zone.zone_id]
        style = f"--tone:{mark.color};--strength:{mark.strength}%"
        text = f"{zone.name}. {mark.headline}. " + ". ".join(f"{k}: {v}" for k, v in mark.details)
        bodies.append(
            f'<g class="zone" data-zone="{zone.zone_id}" style="{style}" tabindex="0" role="button" '
            f'aria-label="{escape(text, quote=True)}">{_body(zone)}</g>'
        )
        if labels_for is None or zone.zone_id in labels_for:
            label = _label(zone, mark, label_size)
            labels.append(f'<g class="tag" data-zone="{zone.zone_id}" style="{style}">{label}</g>')
    left, _ = project(PLATE.x, PLATE.y + PLATE.depth)
    right, _ = project(PLATE.x + PLATE.width, PLATE.y)
    _, bottom = project(PLATE.x + PLATE.width, PLATE.y + PLATE.depth, -0.2)
    top = (
        min(project(z.shape.x, z.shape.y, z.shape.base + z.shape.height)[1] for z in order if z.shape) - 40 * label_size
    )
    margin = 10
    box = f"{left - margin:.0f} {top:.0f} {right - left + 2 * margin:.0f} {bottom - top + margin:.0f}"
    return (
        f'<svg viewBox="{box}" role="group" aria-label="Schematic site plan of the district">'
        f"{_ground()}{''.join(bodies)}{''.join(labels)}</svg>"
    )


_CSS = """
:host, .plan { display: block; font-family: var(--st-font); }
.plan { position: relative; }
svg { width: 100%; height: auto; display: block; overflow: visible; }
.ground { pointer-events: none; }
.plate { fill: light-dark(#eef1f4, #1d2329); }
.plate-front { fill: light-dark(#d9dfe5, #171c21); }
.plate-side { fill: light-dark(#cdd4dc, #12161a); }
.road { fill: light-dark(#dde2e8, #272e36); }
.lane { fill: none; stroke: light-dark(#ffffff, #3d4751); stroke-width: 1.6; stroke-dasharray: 9 8; }
.zone, .tag { cursor: pointer; outline: none; }
.zone {
  --paper: light-dark(#f7f9fb, #333c46);
  --tint: color-mix(in oklab, var(--tone) var(--strength), var(--paper));
}
.roof { fill: var(--tint); }
.front { fill: color-mix(in oklab, var(--tint) 90%, light-dark(#4a5a6b, #000000)); }
.side { fill: color-mix(in oklab, var(--tint) 78%, light-dark(#4a5a6b, #000000)); }
.face { stroke: color-mix(in oklab, var(--tint) 72%, light-dark(#3c4a59, #000000)); stroke-width: .8; stroke-linejoin: round; }
.parapet { fill: color-mix(in oklab, var(--tint) 94%, light-dark(#4a5a6b, #000000)); }
.window { fill: light-dark(rgba(255, 255, 255, .62), rgba(255, 255, 255, .17)); }
.fan { fill: color-mix(in oklab, var(--tint) 62%, light-dark(#4a5a6b, #000000)); }
.hub { fill: var(--tint); }
.lawn { fill: color-mix(in oklab, var(--tone) calc(var(--strength) + 6%), var(--paper)); }
.stripe { fill: color-mix(in oklab, var(--tone) calc(var(--strength) + 16%), var(--paper)); }
.marking { fill: none; stroke: light-dark(rgba(255, 255, 255, .95), rgba(255, 255, 255, .5)); stroke-width: 1.6; }
.shadow { fill: rgba(0, 0, 0, .12); }
.trunk { stroke: light-dark(#8a7a68, #6d6052); stroke-width: 2; }
.crown { fill: color-mix(in oklab, var(--tone) 62%, light-dark(#5d6f62, #26302a)); }
.stem { stroke: light-dark(#5b6876, #97a3af); stroke-width: 1.2; }
.pill {
  fill: light-dark(#ffffff, #14181d); stroke: light-dark(#d3d9e0, #3a444f); stroke-width: 1;
  filter: drop-shadow(0 1px 2px rgba(0, 0, 0, .14));
}
.dot { fill: var(--tone); }
.icon { fill: none; stroke: #ffffff; stroke-width: 1.7; stroke-linecap: round; stroke-linejoin: round; }
.name { font-size: 11.5px; font-weight: 600; fill: var(--st-text-color); }
.value { font-size: 10.5px; fill: light-dark(#5a6673, #a3adb8); font-variant-numeric: tabular-nums; }
.zone.hot .face, .zone:focus-visible .face, .zone.hot .lawn, .zone:focus-visible .lawn { stroke: var(--st-primary-color); stroke-width: 1.6; }
.zone.selected .face, .zone.selected .lawn { stroke: var(--st-primary-color); stroke-width: 2.2; }
.tag.selected .pill, .tag.hot .pill { stroke: var(--st-primary-color); stroke-width: 1.8; }
.tip {
  position: absolute; z-index: 5; pointer-events: none; opacity: 0; min-width: 190px; max-width: 270px; padding: 10px 12px;
  background: light-dark(#ffffff, #1f252c); color: var(--st-text-color); border: 1px solid var(--st-border-color);
  border-radius: 10px; box-shadow: 0 6px 20px rgba(0, 0, 0, .16); font-size: 12.5px; line-height: 1.45;
}
.tip.on { opacity: 1; }
.tip b { display: block; font-size: 13px; font-weight: 650; }
.tip .state { color: light-dark(#5a6673, #a3adb8); margin-bottom: 6px; }
.tip dl { display: grid; grid-template-columns: 1fr auto; gap: 2px 14px; margin: 0; }
.tip dt { color: light-dark(#5a6673, #a3adb8); }
.tip dd { margin: 0; text-align: right; font-variant-numeric: tabular-nums; }
"""

_JS = """
export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const root = parentElement.querySelector('.plan');
  root.innerHTML = data.svg + '<div class="tip" role="presentation"></div>';
  const tip = root.querySelector('.tip');
  const all = (id) => root.querySelectorAll(`[data-zone="${id}"]`);
  const mark = (id, name, on) => all(id).forEach((g) => g.classList.toggle(name, on));
  if (data.selected) mark(data.selected, 'selected', true);

  const show = (id, target) => {
    const info = data.tips[id];
    tip.replaceChildren();
    const title = document.createElement('b');
    title.textContent = info.title;
    const state = document.createElement('div');
    state.className = 'state';
    state.textContent = info.headline;
    const list = document.createElement('dl');
    info.details.forEach(([key, value]) => {
      const dt = document.createElement('dt');
      dt.textContent = key;
      const dd = document.createElement('dd');
      dd.textContent = value;
      list.append(dt, dd);
    });
    tip.append(title, state, list);
    const frame = root.getBoundingClientRect();
    const box = target.getBoundingClientRect();
    const width = tip.offsetWidth, height = tip.offsetHeight;
    let left = box.right - frame.left + 10;
    if (left + width > frame.width) left = box.left - frame.left - width - 10;
    left = Math.max(0, Math.min(left, frame.width - width));
    const top = Math.max(0, Math.min(box.top - frame.top, frame.height - height));
    tip.style.left = `${left}px`;
    tip.style.top = `${top}px`;
    tip.classList.add('on');
  };
  root.querySelectorAll('[data-zone]').forEach((g) => {
    const id = g.dataset.zone;
    const label = root.querySelector(`.tag[data-zone="${id}"] .pill`) || g;
    const enter = () => { mark(id, 'hot', true); show(id, label); };
    const leave = () => { mark(id, 'hot', false); tip.classList.remove('on'); };
    const pick = () => setTriggerValue('zone', id);
    g.addEventListener('pointerenter', enter);
    g.addEventListener('pointerleave', leave);
    g.addEventListener('focus', enter);
    g.addEventListener('blur', leave);
    g.addEventListener('click', pick);
    g.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); pick(); }
    });
  });
}
"""

_component = st.components.v2.component("site_plan", html='<div class="plan"></div>', css=_CSS, js=_JS)


def site_plan(
    marks: dict[str, ZoneMark],
    *,
    key: str,
    selected: str | None = None,
    label_size: float = 1.0,
    labels_for: set[str] | None = None,
    on_pick: Callable[[], None] | None = None,
) -> str | None:
    """Draw the site plan. Returns the id of the zone that was just clicked."""
    tips = {
        zone_id: {"title": ZONE_BY_ID[zone_id].name, "headline": m.headline, "details": [list(d) for d in m.details]}
        for zone_id, m in marks.items()
    }
    result = _component(
        data={
            "svg": build_svg(marks, label_size=label_size, labels_for=labels_for),
            "tips": tips,
            "selected": selected,
        },
        key=key,
        on_zone_change=on_pick or (lambda: None),
    )
    picked = getattr(result, "zone", None)
    return picked if picked in ZONE_BY_ID else None
