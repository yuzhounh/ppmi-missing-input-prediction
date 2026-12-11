"""Space independently drawn manuscript panels in physical units."""
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.transforms import Bbox
import numpy as np
from scipy.optimize import linprog


PT_PER_MM = 72 / 25.4
COLUMN_CLEARANCE = 4.5 * PT_PER_MM
ROW_CLEARANCE = 5.0 * PT_PER_MM
LEGEND_CLEARANCE = 4.5 * PT_PER_MM


def _same_slot(a, b):
    return abs(a - b) < 1.1


def _merge_slots(items, center, aligned=_same_slot):
    slots = []
    for item in sorted(items, key=center):
        item_center = center(item)
        if slots and aligned(item_center, center(slots[-1][0])):
            slots[-1].append(item)
        else:
            slots.append([item])
    return slots


def _collect_panels(fig, renderer, unit):
    panels = []
    extras = []
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        frame = np.array(ax.bbox.extents) / unit
        tight = ax.get_tightbbox(renderer)
        if tight is None or frame[2] <= frame[0] or frame[3] <= frame[1]:
            continue
        envelope = np.array(tight.extents) / unit
        existing = next((p for p in panels if np.max(abs(p["frame"] - frame)) < 0.7), None)
        if existing:
            existing["axes"].append(ax)
            existing["envelope"] = np.array([
                *np.minimum(existing["envelope"][:2], envelope[:2]),
                *np.maximum(existing["envelope"][2:], envelope[2:]),
            ])
            continue
        panel = {"axes": [ax], "frame": frame, "envelope": envelope, "attached": []}
        if getattr(ax, "_colorbar", None) is not None:
            extras.append(panel)
        else:
            panels.append(panel)
    for extra in extras:
        colorbar = extra["axes"][0]._colorbar
        owner = next((p for p in panels if colorbar.mappable.axes in p["axes"]), None)
        if owner is None:
            return []
        parents = getattr(extra["axes"][0], "_colorbar_info", {}).get("parents", [])
        if len(parents) > 1:
            return []
        owner["attached"].append(extra)
        owner["envelope"] = np.array([
            *np.minimum(owner["envelope"][:2], extra["envelope"][:2]),
            *np.maximum(owner["envelope"][2:], extra["envelope"][2:]),
        ])
    return panels


def _fit_columns(panels, width, tolerance, left_margin):
    """Keep aligned columns and maximize the size of every plotting rectangle."""
    slots = _merge_slots(panels, lambda p: (p["frame"][0] + p["frame"][2]) / 2)
    for index, slot in enumerate(slots):
        for panel in slot:
            panel["column"] = index
    count = len(slots)
    constraints, limits = [], []

    def constrain(entries, maximum):
        row = np.zeros(count + 1)
        for index, value in entries:
            row[index] += value
        constraints.append(row)
        limits.append(maximum)

    for p in panels:
        x0, y0, x1, y1 = p["frame"]
        l, b, r, t = p["envelope"] - p["frame"]
        half = (x1 - x0) / 2
        p["outset"] = l, b, r, t
        p["half"] = half
        constrain([(p["column"], -1), (count, half)], l - left_margin)
        constrain([(p["column"], 1), (count, half)], width - 3.0 - r)
        for q in panels:
            q0, z0, q1, z1 = q["frame"]
            if q0 < x1 - 0.6 or min(y1, z1) - max(y0, z0) < 3:
                continue
            intervening = any(
                x1 - 0.6 <= o["frame"][0] < q0 - 0.6
                and min(y1, z1, o["frame"][3]) - max(y0, z0, o["frame"][1]) >= 3
                for o in panels
            )
            if intervening:
                continue
            # Ignore the looseness between diagonally placed panels.
            whitespace = COLUMN_CLEARANCE + tolerance + r - (q["envelope"][0] - q0)
            constrain(
                [(p["column"], 1), (q["column"], -1), (count, half + (q1 - q0) / 2)],
                -whitespace,
            )
            p.setdefault("right", []).append(q)
    cost = np.zeros(count + 1)
    cost[-1] = -1
    limits = np.array(limits)
    constraints = np.array(constraints)
    result = linprog(cost, A_ub=constraints, b_ub=limits, bounds=[(0, width)] * count + [(0.72, 1)], method="highs")
    if not result.success:
        return None
    scale = result.x[-1]
    # Among equally large layouts, minimize change in alignments and close only
    # the adjacent gutters that can be made equal in the common grid.
    centers = np.array([np.mean([(p["frame"][0] + p["frame"][2]) / 2 for p in group]) for group in slots])
    preferred = []
    for i in range(count):
        row = np.zeros(2 * count)
        row[i] = 1
        row[count + i] = -1
        preferred.append(row)
        row = np.zeros(2 * count)
        row[i] = -1
        row[count + i] = -1
        preferred.append(row)
    for p in panels:
        for q in p.get("right", []):
            row = np.zeros(2 * count)
            row[p["column"]] = -1
            row[q["column"]] = 1
            preferred.append(row)
    shortest = []
    for p in panels:
        for q in p.get("right", []):
            shortest.append(
                COLUMN_CLEARANCE + tolerance
                + p["outset"][2] - q["outset"][0]
                + scale * (p["half"] + q["half"])
            )
    recenter = linprog(
        np.r_[np.zeros(count), np.ones(count)],
        A_ub=np.r_[np.c_[constraints[:, :count], np.zeros((len(constraints), count))], preferred],
        b_ub=np.r_[limits - constraints[:, -1] * scale, np.column_stack((centers, -centers)).ravel(),
                    np.array(shortest) + 1.6],
        bounds=[(0, width)] * count + [(0, None)] * count,
        method="highs",
    )
    return scale, (recenter.x if recenter.success else result.x)[:count]


def _pack_rows(panels, scale, lower, tolerance):
    rows = _merge_slots(panels, lambda p: (p["frame"][1] + p["frame"][3]) / 2,
                        lambda a, b: abs(a - b) < max(1.1, min(p["frame"][3] - p["frame"][1] for p in panels) * 0.15))
    prev_top = lower
    for index, row in enumerate(rows):
        low = min(
            -(p["frame"][3] - p["frame"][1]) * scale / 2 + p["outset"][1]
            for p in row
        )
        cy = prev_top - low + (ROW_CLEARANCE + tolerance if index else 0)
        prev_top = max(
            cy + (p["frame"][3] - p["frame"][1]) * scale / 2 + p["outset"][3]
            for p in row
        )
        for p in row:
            p["cy"] = cy
            if index:
                p["below"] = rows[index - 1]
    return prev_top


def apply_panel_clearances(fig, *, _attempt=0):
    """Apply 4.5 mm column and 5.0 mm row clearances at export width.

    Let the caller retain its tailored layout for spanning axes and shared
    structures. Twin axes move together with the geometry of their parent.
    """
    if getattr(fig, "_panel_clearances_applied", False):
        return fig._panel_clearance_result
    fig._panel_clearances_applied = True
    old_canvas = fig.canvas
    if not hasattr(old_canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    unit = fig.dpi / 72
    width, height = fig.get_size_inches() * 72
    panels = _collect_panels(fig, renderer, unit)
    if len(panels) < 2:
        fig.set_canvas(old_canvas)
        fig._panel_clearance_result = {"status": "shared or specialized axes"}
        return fig._panel_clearance_result
    spanning = set()
    for p in panels:
        p.pop("right", None)
        for q in panels:
            if p is q:
                continue
            x0, y0, x1, y1 = p["frame"]
            u0, v0, u1, v1 = q["frame"]
            x_overlap = min(x1, u1) - max(x0, u0)
            y_overlap = min(y1, v1) - max(y0, v0)
            if x_overlap > 2 and y_overlap > 2:
                fig.set_canvas(old_canvas)
                fig._panel_clearance_result = {"status": "overlaid axes or inset"}
                return fig._panel_clearance_result
            if x_overlap > 2 and y_overlap <= 2:
                dy = abs((y0 + y1 - v0 - v1) / 2)
                if dy < max(y1 - y0, v1 - v0) * 0.67:
                    fig.set_canvas(old_canvas)
                    fig._panel_clearance_result = {"status": "shared supporting rows"}
                    return fig._panel_clearance_result
            if y_overlap > 2 and x_overlap <= 2:
                ph, qh = y1 - y0, v1 - v0
                if ph > qh * 1.3 and abs((y0 + y1 - v0 - v1) / 2) > min(ph, qh) * 0.15:
                    spanning.add(id(p))

    tolerance = 0.0
    old_floor = min(p["envelope"][1] for p in panels)
    old_ceiling = max(p["envelope"][3] for p in panels)
    external = []
    for obj in [*fig.legends, *fig.texts]:
        if not obj.get_visible():
            continue
        bounds = obj.get_window_extent(renderer)
        extent = np.array(bounds.extents) / unit
        if extent[3] <= old_floor + 1:
            edge = "bottom"
        elif extent[1] >= old_ceiling - 1:
            edge = "top"
        elif obj in fig.texts and extent[2] < min(p["envelope"][0] for p in panels) + 1:
            edge = "left"
        else:
            fig.set_canvas(old_canvas)
            fig._panel_clearance_result = {"status": "shared internal legend or annotation"}
            return fig._panel_clearance_result
        if obj in fig.legends:
            anchor = np.array(obj.get_bbox_to_anchor().extents) / unit
            if anchor[3] - anchor[1] > height * 0.8:
                anchor = np.array([width / 2, extent[1] if edge == "bottom" else extent[3]] * 2)
                obj.set_loc("lower center" if edge == "bottom" else "upper center")
            external.append((obj, edge, extent, anchor))
        else:
            anchor = np.array(obj.get_transform().transform(obj.get_position())) / unit
            external.append((obj, edge, extent, anchor))

    bottom = [e for e in external if e[1] == "bottom"]
    top = [e for e in external if e[1] == "top"]
    left = [e for e in external if e[1] == "left"]
    margin = max(e[2][2] for e in left) + 4 if left else 3.0
    chosen = _fit_columns(panels, width, tolerance, margin)
    if not chosen:
        fig.set_canvas(old_canvas)
        fig._panel_clearance_result = {"status": "insufficient column width"}
        return fig._panel_clearance_result
    scale, centers = chosen
    floor = 3.0
    if bottom:
        floor = max(e[2][3] for e in bottom) + LEGEND_CLEARANCE
    ordinary = [p for p in panels if id(p) not in spanning]
    across_rows = [p for p in panels if id(p) in spanning]
    if not ordinary:
        ordinary, across_rows = panels, []
    ceiling = _pack_rows(ordinary, scale, floor, tolerance)
    section_height = ceiling - floor
    for p in across_rows:
        half = (p["frame"][3] - p["frame"][1]) * scale / 2
        p["cy"] = max(floor + half - p["outset"][1], floor + section_height / 2)
        ceiling = max(ceiling, p["cy"] + half + p["outset"][3])
    top_offset = ceiling - old_ceiling
    if top:
        top_offset += max(0.0, 5 - (min(e[2][1] for e in top) - old_ceiling))
    new_height = (max(e[2][3] for e in top) + top_offset if top else ceiling) + 3.0

    fig.set_layout_engine(None)
    fig.set_size_inches(width / 72, new_height / 72)
    for panel in panels:
        x0, y0, x1, y1 = panel["frame"]
        ox, oy = (x0 + x1) / 2, (y0 + y1) / 2
        cx, cy = centers[panel["column"]], panel["cy"]
        for group in (panel, *panel["attached"]):
            u0, v0, u1, v1 = group["frame"]
            left = (cx + (u0 - ox) * scale) / width
            bottom_y = (cy + (v0 - oy) * scale) / new_height
            axes_width = (u1 - u0) * scale / width
            axes_height = (v1 - v0) * scale / new_height
            for ax in group["axes"]:
                ax.set_axes_locator(None)
                ax.set_position([left, bottom_y, axes_width, axes_height])
    for obj, edge, extent, anchor in external:
        offset = top_offset if edge == "top" else (new_height - height) / 2 if edge == "left" else 0
        if obj in fig.legends:
            ax0, ay0, ax1, ay1 = anchor
            obj.set_bbox_to_anchor(
                Bbox.from_extents(ax0 / width, (ay0 + offset) / new_height,
                                  ax1 / width, (ay1 + offset) / new_height),
                transform=fig.transFigure,
            )
        else:
            obj.set_transform(fig.transFigure)
            obj.set_position((anchor[0] / width, (anchor[1] + offset) / new_height))

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    final = _collect_panels(fig, renderer, unit)
    measured = {id(p["axes"][0]): p["envelope"] for p in final}
    dx, dy = [], []
    for p in panels:
        e = measured[id(p["axes"][0])]
        for q in p.get("right", []):
            dx.append((measured[id(q["axes"][0])][0] - e[2]) / PT_PER_MM)
        for q in p.get("below", []):
            dy.append((e[1] - measured[id(q["axes"][0])][3]) / PT_PER_MM)
    fig.set_canvas(old_canvas)
    if _attempt < 3 and (min(dx, default=4.5) < 4.49 or min(dy, default=5.0) < 4.99):
        fig._panel_clearances_applied = False
        return apply_panel_clearances(fig, _attempt=_attempt + 1)
    fig._panel_clearance_result = {
        "status": "adjusted", "column_mm": sorted(round(x, 2) for x in dx),
        "row_mm": sorted(round(x, 2) for x in dy), "scale": round(scale, 3),
        "height_mm": round(new_height / PT_PER_MM, 2),
    }
    return fig._panel_clearance_result
