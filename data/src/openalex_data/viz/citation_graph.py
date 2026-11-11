from dataclasses import dataclass
from pathlib import Path

import igraph as ig
import numpy as np
import pandas as pd

from openalex_data.client import OpenAlexClient
from openalex_data.ids import short_id

MUTED_PALETTE = [
    "#7aa6c2", "#c49a6c", "#8fb59a", "#b58db5", "#c2b97a", "#7fb3b0",
    "#c28a8a", "#9a9ec4", "#a8b88a", "#c4a3b8", "#8aa3a8", "#b8a68a",
]
OTHER_COLOR = "#5a5f66"


@dataclass(frozen=True)
class CitationGraph:
    nodes: pd.DataFrame
    links: pd.DataFrame


def load_citation_graph(
    processed: Path,
    years: tuple[int, int] | None = None,
    min_external_citations: int = 10,
) -> CitationGraph:
    works = pd.read_parquet(
        processed / "works.parquet",
        columns=["work_id", "title", "publication_year", "cited_by_count"],
    )
    if years:
        works = works[works.publication_year.between(*years)]
    refs = pd.read_parquet(processed / "work_references.parquet")
    refs = refs[refs.work_id.isin(works.work_id)]

    # Keep citations into the corpus plus papers outside it cited often enough to be hubs
    cited_counts = refs.referenced_work_id.value_counts()
    hubs = cited_counts.index[cited_counts >= min_external_citations]
    links = refs[refs.referenced_work_id.isin(works.work_id) | refs.referenced_work_id.isin(hubs)]
    links = links.rename(columns={"work_id": "source", "referenced_work_id": "target"})

    # Build one node per paper that appears in a kept citation
    node_ids = pd.Index(pd.unique(links[["source", "target"]].to_numpy().ravel()))
    nodes = pd.DataFrame({"id": node_ids}).merge(
        works.rename(columns={"work_id": "id"}), on="id", how="left"
    )
    nodes["in_corpus"] = nodes.title.notna()
    nodes["title"] = nodes.title.fillna("(cited, outside corpus) " + nodes.id)
    nodes["citations_from_corpus"] = nodes.id.map(cited_counts).fillna(0).astype(int)
    nodes["size"] = np.log1p(nodes.citations_from_corpus) + 1
    return CitationGraph(nodes.reset_index(drop=True), links.reset_index(drop=True))


def label_external_hubs(
    graph: CitationGraph, client: OpenAlexClient, n: int = 100
) -> CitationGraph:
    external = graph.nodes[~graph.nodes.in_corpus].nlargest(n, "citations_from_corpus")
    params = {"filter": f"openalex:{'|'.join(external.id)}", "select": "id,title"}
    page = client.list("works", params)
    titles = {short_id(work["id"]): work["title"] for work in page["results"] if work["title"]}
    nodes = graph.nodes.assign(title=graph.nodes.id.map(titles).fillna(graph.nodes.title))
    return CitationGraph(nodes, graph.links)


def add_communities(
    graph: CitationGraph, processed: Path, top: int = len(MUTED_PALETTE)
) -> CitationGraph:
    index = pd.Series(range(len(graph.nodes)), index=graph.nodes.id)
    edges = np.column_stack([index[graph.links.source], index[graph.links.target]])
    g = ig.Graph(n=len(graph.nodes), edges=edges, directed=False)
    membership = pd.Series(g.community_leiden(objective_function="modularity").membership)

    # Name the largest communities and fold the long tail into "other"
    ranked = membership.value_counts().index[:top]
    names = _name_communities(graph.nodes.id, membership, ranked, processed)
    community = membership.map(names).fillna("other").to_numpy()
    nodes = graph.nodes.assign(community=community, cluster=membership.astype(str).to_numpy())
    return CitationGraph(nodes, graph.links)


def sample_points(
    graph: CitationGraph,
    hub_citations: int = 10,
    min_degree: int = 3,
    fraction: float = 0.5,
    seed: int = 0,
) -> CitationGraph:
    degree = pd.concat([graph.links.source, graph.links.target]).value_counts()
    nodes = graph.nodes.assign(degree=graph.nodes.id.map(degree).fillna(0).to_numpy())

    # Keep every hub and a random share of the remaining well-connected papers
    rng = np.random.default_rng(seed)
    is_hub = nodes.citations_from_corpus >= hub_citations
    sampled = (nodes.degree >= min_degree) & (rng.random(len(nodes)) < fraction)
    kept = nodes.id[is_hub | sampled]
    links = graph.links[graph.links.source.isin(kept) & graph.links.target.isin(kept)]

    # Drop papers that lost all their links in the sample
    linked = pd.unique(links[["source", "target"]].to_numpy().ravel())
    nodes = nodes[nodes.id.isin(linked)].drop(columns="degree")
    return CitationGraph(nodes.reset_index(drop=True), links.reset_index(drop=True))


def for_cosmograph(frame: pd.DataFrame) -> pd.DataFrame:
    # Convert pandas string columns to object so Arrow emits `string`, not `large_string`
    strings = frame.select_dtypes(include="string").columns
    return frame.astype({column: object for column in strings})


def community_colors(graph: CitationGraph) -> dict[str, str]:
    sizes = graph.nodes.community.value_counts()
    clusters = [name for name in sizes.index if name != "other"]
    return {**dict(zip(clusters, MUTED_PALETTE)), "other": OTHER_COLOR}


def _name_communities(
    node_ids: pd.Series, membership: pd.Series, ranked: pd.Index, processed: Path
) -> dict[int, str]:
    keywords = pd.read_parquet(processed / "work_keywords.parquet", columns=["work_id", "keyword"])
    keywords = keywords.merge(
        pd.DataFrame({"work_id": node_ids, "community": membership}), on="work_id"
    )

    # Pick each community's keyword that is both frequent and over-represented in it
    overall = keywords.keyword.value_counts(normalize=True)
    names = {}
    for community in ranked:
        counts = keywords.keyword[keywords.community == community].value_counts()
        share = counts / counts.sum()
        score = share * np.log(share / overall[counts.index])
        names[community] = score.idxmax() if len(score) else f"cluster {len(names) + 1}"
    return names
