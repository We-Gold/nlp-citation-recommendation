from pathlib import Path

from cosmograph import cosmo
from ipywidgets.embed import embed_minimal_html

from openalex_data.viz.citation_graph import CitationGraph, community_colors, for_cosmograph

BACKGROUND = "#111418"
FONT = "'Inter', -apple-system, BlinkMacSystemFont, 'Helvetica Neue', sans-serif"
WIDGET_CSS = f"""
.wrapper {{ height: calc(100vh - 24px); }}
.wrapper, .wrapper * {{
  --cosmograph-ui-font-family: {FONT};
  font-family: {FONT} !important;
}}
"""
PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{title}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap">
<style>html, body {{ margin: 0; padding: 12px; background: %s; }}</style>
</head>
<body>
{snippet}
</body>
</html>
""" % BACKGROUND


def build_widget(graph: CitationGraph, labeled_hubs: int = 30):
    hubs = graph.nodes.nlargest(labeled_hubs, "citations_from_corpus").id.tolist()
    widget = cosmo(
        points=for_cosmograph(graph.nodes),
        links=for_cosmograph(graph.links),
        point_id_by="id",
        point_label_by="title",
        point_size_by="size",
        point_size_scale=0.4,
        point_color_by="community",
        point_color_strategy="map",
        point_color_by_map=community_colors(graph),
        link_source_by="source",
        link_target_by="target",
        link_color="#9aa4b1",
        link_width=0.3,
        link_visibility_min_transparency=0.02,
        background_color=BACKGROUND,
        show_labels_for=hubs,
        point_cluster_by="cluster",
        space_size=8192,
        simulation_cluster=0.6,
        simulation_repulsion=1.2,
        simulation_gravity=0.05,
        simulation_link_spring=0.3,
        disable_point_size_legend=True,
        disable_link_width_legend=True,
    )

    # Fill the window instead of the fixed 450px height and switch every font to Inter
    widget._css = widget._css + WIDGET_CSS
    return widget


def write_html(widget, path: Path, title: str = "Citation graph") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    # Keep default-valued traits, since the widget's JavaScript and CSS live there
    embed_minimal_html(
        path, views=[widget], title=title, template=PAGE_TEMPLATE, drop_defaults=False
    )
