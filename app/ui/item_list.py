"""A list of clickable rows with an icon, a title, a second line and a value on the right."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import streamlit as st

from .site_plan import ICONS


@dataclass(frozen=True)
class Item:
    """One row."""

    item_id: str
    title: str
    text: str
    value: str = ""
    unit: str = ""
    tone: str = "#75818e"
    icon: str = "info"


_CSS = """
:host { display: block; font-family: var(--st-font); }
.rows { display: grid; }
.row {
  display: grid; grid-template-columns: 26px minmax(0, 1fr) auto; column-gap: 12px; align-items: center;
  width: 100%; padding: 10px; margin: 0; border: 0; border-bottom: 1px solid var(--st-border-color);
  background: none; color: var(--st-text-color); font: inherit; text-align: left; cursor: pointer;
}
.row:last-child { border-bottom: 0; }
.row:hover { background: var(--st-secondary-background-color); }
.row:focus-visible { outline: 2px solid var(--st-primary-color); outline-offset: -2px; border-radius: 6px; }
.row[aria-current="true"] { background: color-mix(in oklab, var(--st-primary-color) 11%, transparent); }
.mark { width: 26px; height: 26px; border-radius: 50%; background: var(--tone); display: grid; place-items: center; }
.mark svg { width: 18px; height: 18px; fill: none; stroke: #fff; stroke-width: 1.6; stroke-linecap: round; stroke-linejoin: round; }
.title { font-size: 14px; font-weight: 600; line-height: 1.35; }
.text { font-size: 12.5px; line-height: 1.4; color: light-dark(#5a6673, #a3adb8); }
.value { text-align: right; font-size: 14px; font-weight: 600; font-variant-numeric: tabular-nums; white-space: nowrap; }
.unit { font-size: 12px; font-weight: 400; color: light-dark(#5a6673, #a3adb8); }
"""

_JS = """
export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  const root = parentElement.querySelector('.rows');
  const add = (parent, tag, name, text) => {
    const node = document.createElement(tag);
    node.className = name;
    if (text !== undefined) node.textContent = text;
    parent.append(node);
    return node;
  };
  root.replaceChildren();
  data.items.forEach((item) => {
    const row = add(root, 'button', 'row');
    row.type = 'button';
    if (item.item_id === data.selected) row.setAttribute('aria-current', 'true');
    const mark = add(row, 'span', 'mark');
    mark.style.setProperty('--tone', item.tone);
    mark.innerHTML = `<svg viewBox="0 0 16 16" aria-hidden="true">${data.icons[item.icon]}</svg>`;
    const body = add(row, 'span', 'body');
    add(body, 'div', 'title', item.title);
    add(body, 'div', 'text', item.text);
    const side = add(row, 'span', 'side');
    if (item.value) add(side, 'div', 'value', item.value);
    if (item.unit) add(side, 'div', 'value unit', item.unit);
    row.addEventListener('click', () => setTriggerValue('item', item.item_id));
  });
}
"""

_component = st.components.v2.component("item_list", html='<div class="rows"></div>', css=_CSS, js=_JS)


def item_list(items: list[Item], *, key: str, selected: str | None = None) -> str | None:
    """Draw the rows. Returns the id of the row that was just clicked."""
    result = _component(
        data={"items": [asdict(x) for x in items], "selected": selected, "icons": ICONS},
        key=key,
        on_item_change=lambda: None,
    )
    picked = getattr(result, "item", None)
    return picked if picked in {x.item_id for x in items} else None
