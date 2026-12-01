import numpy as np
import pyarrow as pa
import torch

from citerec.config import PprConfig
from citerec.evaluation.cases import EvalCase
from citerec.retrieval.base import Query, Retriever, days_since_epoch
from citerec.retrieval.graph import Graph, LoadedRelation
from citerec.retrieval.rrf import RrfRetriever
from citerec.retrieval.specter2 import Specter2Retriever


class Csr:
    """One direction of a relation as tensors: each row's links are targets[offsets[row]:offsets[row + 1]]."""

    def __init__(self, offsets: np.ndarray, targets: np.ndarray, device: torch.device):
        self.offsets = torch.from_numpy(offsets).to(device)
        self.targets = torch.from_numpy(targets).to(device)
        self.degrees = self.offsets[1:] - self.offsets[:-1]
        # Binary search steps that cover the longest list
        self.search_steps = int(self.degrees.max()).bit_length() if len(self.degrees) else 0

    def visible(self, rows: torch.Tensor, published: torch.Tensor, cutoff: int) -> torch.Tensor:
        """Count each row's links to works published before the cutoff, which come first since lists run oldest first."""

        low, high = self.offsets[rows], self.offsets[rows + 1]
        starts = low
        last = max(len(self.targets) - 1, 0)
        for _ in range(self.search_steps):
            searching = low < high
            middle = (low + high) // 2
            earlier = published[self.targets[middle.clamp(max=last)].long()] < cutoff
            low = torch.where(searching & earlier, middle + 1, low)
            high = torch.where(searching & ~earlier, middle, high)
        return low - starts

    def links(self, rows: torch.Tensor, counts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """List the first `counts` links of each row, with the position in `rows` each one came from."""

        sources = torch.repeat_interleave(torch.arange(len(rows), device=rows.device), counts)
        firsts = torch.cumsum(counts, 0) - counts
        positions = self.offsets[rows][sources] + torch.arange(len(sources), device=rows.device) - firsts[sources]
        return self.targets[positions].long(), sources

    def pick(self, rows: torch.Tensor, counts: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """Pick one of the first `counts` links of each row uniformly; every count must be positive."""

        draws = torch.rand(len(rows), generator=generator, device=rows.device, dtype=torch.float64)
        return self.targets[self.offsets[rows] + (draws * counts).long()].long()


class TensorRelation:
    """A relation's links on the device. An entity relation goes from a work to an entity and back to its works."""

    def __init__(self, relation: LoadedRelation, device: torch.device):
        self.name = relation.name
        self.entity = relation.entity
        self.forward = Csr(relation.offsets, relation.targets, device)
        self.backward = Csr(relation.entity_offsets, relation.entity_targets, device) if relation.entity else None

    def counts(self, rows: torch.Tensor, published: torch.Tensor, cutoff: int) -> torch.Tensor:
        """Links each work can follow: visible works, or any entity, since an entity always leads back to a visible work."""

        if self.entity:
            return self.forward.degrees[rows]
        return self.forward.visible(rows, published, cutoff)

    def hit_chances(self, rows: torch.Tensor, hits: torch.Tensor, published: torch.Tensor, cutoff: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Each row's chance that one step through this relation lands on a hit, and whether it has any link to follow."""

        counts = self.counts(rows, published, cutoff)
        targets, sources = self.forward.links(rows, counts)
        if self.entity:
            # The chance from each entity is the share of its visible works that are hits
            visible = self.backward.visible(targets, published, cutoff)
            works, entities = self.backward.links(targets, visible)
            chances = torch.bincount(entities, weights=hits[works].float(), minlength=len(targets)) / visible.clamp(min=1)
        else:
            chances = hits[targets].float()
        return torch.bincount(sources, weights=chances, minlength=len(rows)) / counts.clamp(min=1), counts > 0


class PprGraph:
    """The graph's relations and publication days on one device, shared by every PPR variant."""

    def __init__(self, graph: Graph, published: np.ndarray, device: str):
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
        self.published = torch.tensor(published, device=self.device)
        self.relations = {relation.name: TensorRelation(relation, self.device) for relation in graph.relations}

    @property
    def works(self) -> int:
        return len(self.published)


class PprRetriever(Retriever):
    """Approximate personalized PageRank from the RRF seeds over the heterogeneous graph, computed like FORA.

    The seeds share the starting mass by RRF score, optionally times their reference count to a
    power. From a work, a walk stops with probability alpha; otherwise it picks a relation by its
    weight among those the work has links through, then a linked work uniformly (passing through
    an author, venue and so on for entity relations). Walks at a work with nothing to follow are
    dropped. Forward push spreads the mass exactly until every node's residual is below r_max
    times its link count, then random walks from the residuals estimate where the rest ends up.
    Works are ranked by their estimated PageRank, except that each seed's own score is
    seed_mass × alpha × its RRF share in place of the mass it keeps by stopping where it starts,
    so weighting seeds by reference count doesn't also inflate their own scores.

    Only works published before the query are ever reached, which also keeps out the query itself.
    """

    name = "ppr"

    def __init__(self, rrf: RrfRetriever, specter2: Specter2Retriever, graph: PprGraph, settings: PprConfig):
        self.rrf = rrf
        self.specter2 = specter2
        self.graph = graph
        self.settings = settings

        works = len(specter2.work_ids)
        if graph.works != works:
            raise ValueError(f"The graph covers {graph.works:,} works but {works:,} are embedded; rebuild the graph")

        self.relations = [relation for name, relation in graph.relations.items() if settings.relations.get(name, 0) > 0]
        self.weights = torch.tensor([settings.relations[relation.name] for relation in self.relations], device=graph.device)
        # A work's links over every relation it may follow, which scales its push threshold
        self.degrees = sum(relation.forward.degrees for relation in self.relations).float()

        if settings.seed_degree and "cites" not in graph.relations:
            raise ValueError("ppr.seed_degree weights seeds by their references, so the cites relation must be used")

    def search(self, queries: list[Query], depth: int) -> list[list[str]]:
        seeds = self.rrf.search_scored(queries, self.settings.seeds)

        rankings = []
        for query, query_seeds in zip(queries, seeds):
            if not query_seeds:
                rankings.append([])
                continue

            # Seed each query's generator from its ID, so results don't depend on batching
            entropy = [self.settings.seed, int(query.work_id.lstrip("W") or 0)]
            generator = torch.Generator(self.graph.device)
            generator.manual_seed(int(np.random.SeedSequence(entropy).generate_state(1)[0]))

            rows = self.specter2.rows([work_id for work_id, _score in query_seeds])
            scores = np.array([score for _work_id, score in query_seeds])
            pagerank = self._pagerank(rows, scores / scores.sum(), days_since_epoch(query.published), generator)
            rankings.append(self._top(pagerank, depth))
        return rankings

    def _personalization(self, rows: np.ndarray, shares: np.ndarray) -> np.ndarray:
        """Each seed's share of the starting mass: its RRF score times its reference count to the seed_degree power.

        A work's mass is split evenly over its references, so a seed with many references would
        otherwise give each one less; seed_degree = 1 undoes that split for the first hop.
        """

        if not self.settings.seed_degree:
            return shares
        references = self.graph.relations["cites"].forward.degrees[torch.from_numpy(rows).to(self.graph.device)]
        weights = shares * np.maximum(references.cpu().numpy(), 1) ** self.settings.seed_degree
        return weights / weights.sum()

    def _pagerank(self, seed_rows: np.ndarray, shares: np.ndarray, cutoff: int, generator: torch.Generator) -> torch.Tensor:
        """Estimate every work's PageRank for one query from the seeds' RRF shares: exact push, then walks from what's left."""

        device = self.graph.device
        start = self._personalization(seed_rows, shares)
        estimate = torch.zeros(self.graph.works, device=device)
        residual = torch.zeros(self.graph.works, device=device)
        residual[torch.from_numpy(seed_rows).to(device)] = torch.from_numpy(start).float().to(device)
        entity_residual = {
            relation.name: torch.zeros(len(relation.backward.degrees), device=device) for relation in self.relations if relation.entity
        }

        self._push(estimate, residual, entity_residual, cutoff)
        if self.settings.walks:
            self._walk(estimate, residual, entity_residual, cutoff, generator)

        # Swap the mass each seed kept by stopping where it started for its own score
        own = self.settings.alpha * (self.settings.seed_mass * shares - start)
        estimate[torch.from_numpy(seed_rows).to(device)] += torch.from_numpy(own).float().to(device)
        return estimate.clamp_(min=0)

    def _push(self, estimate: torch.Tensor, residual: torch.Tensor, entity_residual: dict[str, torch.Tensor], cutoff: int) -> None:
        """Spread mass exactly, round by round, until every node's residual is below r_max times its link count."""

        settings = self.settings
        published = self.graph.published
        entity_relations = [relation for relation in self.relations if relation.entity]

        while True:
            rows = torch.nonzero(residual > settings.r_max * self.degrees).squeeze(1)
            entities = {
                relation.name: torch.nonzero(entity_residual[relation.name] > settings.r_max * relation.backward.degrees).squeeze(1)
                for relation in entity_relations
            }
            if not len(rows) and not any(len(found) for found in entities.values()):
                return

            # A work keeps alpha of its mass and passes the rest along its links
            mass = residual[rows]
            residual[rows] = 0
            estimate[rows] += settings.alpha * mass
            self._spread(rows, (1 - settings.alpha) * mass, estimate, residual, entity_residual, cutoff)

            # An entity passes all its mass on to its visible works
            for relation in entity_relations:
                found = entities[relation.name]
                mass = entity_residual[relation.name][found]
                entity_residual[relation.name][found] = 0
                counts = relation.backward.visible(found, published, cutoff)
                targets, sources = relation.backward.links(found, counts)
                residual.index_add_(0, targets, (mass / counts.clamp(min=1))[sources])

    def _spread(
        self,
        rows: torch.Tensor,
        mass: torch.Tensor,
        estimate: torch.Tensor,
        residual: torch.Tensor,
        entity_residual: dict[str, torch.Tensor],
        cutoff: int,
    ) -> None:
        """Pass each row's mass along its relations by weight, split evenly over each relation's links."""

        # Mass at works with nothing to follow is dropped, as their walks would be
        counts, weights, totals = self._choices(rows, cutoff)
        shares = mass[:, None] * weights / totals.clamp(min=1e-12)[:, None] / counts.clamp(min=1)
        for index, relation in enumerate(self.relations):
            targets, sources = relation.forward.links(rows, counts[:, index])
            (entity_residual[relation.name] if relation.entity else residual).index_add_(0, targets, shares[sources, index])

    def _walk(
        self,
        estimate: torch.Tensor,
        residual: torch.Tensor,
        entity_residual: dict[str, torch.Tensor],
        cutoff: int,
        generator: torch.Generator,
    ) -> None:
        """Send about `walks` random walks from the nodes still holding mass, each carrying an equal part of it."""

        settings = self.settings
        published = self.graph.published
        total = residual.sum() + sum(values.sum() for values in entity_residual.values())
        if total <= 0:
            return
        per_mass = settings.walks / total

        # Walks from an entity start at one of its visible works
        rows = torch.nonzero(residual).squeeze(1)
        positions, carried = repeat_walks(rows, residual[rows], per_mass)
        positions, carried = [positions], [carried]
        for relation in self.relations:
            if relation.entity:
                found = torch.nonzero(entity_residual[relation.name]).squeeze(1)
                found, mass = repeat_walks(found, entity_residual[relation.name][found], per_mass)
                positions.append(relation.backward.pick(found, relation.backward.visible(found, published, cutoff), generator))
                carried.append(mass)
        positions, carried = torch.cat(positions), torch.cat(carried)

        for _ in range(settings.max_steps):
            # Walks that stop leave their mass where they are; walks with nothing to follow are dropped
            counts, weights, totals = self._choices(positions, cutoff)
            stopped = torch.rand(len(positions), generator=generator, device=positions.device) < settings.alpha
            estimate.index_add_(0, positions[stopped], carried[stopped])

            moving = ~stopped & (totals > 0)
            positions, carried = positions[moving], carried[moving]
            if not len(positions):
                return
            positions = self._step(positions, counts[moving], weights[moving], totals[moving], cutoff, generator)

        # Walks still going at the step limit end where they are
        estimate.index_add_(0, positions, carried)

    def _step(
        self,
        rows: torch.Tensor,
        counts: torch.Tensor,
        weights: torch.Tensor,
        totals: torch.Tensor,
        cutoff: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Move each walk through a relation picked by weight to a uniformly chosen visible work."""

        thresholds = torch.rand(len(rows), generator=generator, device=rows.device) * totals
        choices = (torch.cumsum(weights, 1) <= thresholds[:, None]).sum(1).clamp(max=len(self.relations) - 1)

        moved = rows.clone()
        for index, relation in enumerate(self.relations):
            chosen = choices == index
            if not chosen.any():
                continue
            targets = relation.forward.pick(rows[chosen], counts[chosen, index], generator)
            if relation.entity:
                targets = relation.backward.pick(targets, relation.backward.visible(targets, self.graph.published, cutoff), generator)
            moved[chosen] = targets
        return moved

    def _choices(self, rows: torch.Tensor, cutoff: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Each row's link count per relation, the relation weights it can use, and their total."""

        counts = torch.stack([relation.counts(rows, self.graph.published, cutoff) for relation in self.relations], 1)
        weights = (counts > 0) * self.weights
        return counts, weights, weights.sum(1)

    def _top(self, pagerank: torch.Tensor, depth: int) -> list[str]:
        """Rank works by PageRank, breaking ties by row."""

        scores, rows = torch.topk(pagerank, min(depth, len(pagerank)))
        scores, rows = scores.cpu().numpy(), rows.cpu().numpy()
        rows = rows[scores > 0]
        scores = scores[scores > 0]
        order = np.lexsort((rows, -scores))
        return self.specter2.work_ids.take(pa.array(rows[order])).to_pylist()


def repeat_walks(nodes: torch.Tensor, mass: torch.Tensor, per_mass: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Give each node ⌈mass × per_mass⌉ walks, each carrying an equal part of its mass."""

    walks = torch.ceil(mass * per_mass).long()
    return torch.repeat_interleave(nodes, walks), torch.repeat_interleave(mass / walks, walks)


def hit_rates(graph: PprGraph, seeds: RrfRetriever, specter2: Specter2Retriever, cases: list[EvalCase], depth: int) -> dict[str, float]:
    """How often one step from a seed through each relation lands on a true citation of its query.

    Averaged over every seed with a link through the relation, across the given papers.
    """

    totals = {name: 0.0 for name in graph.relations}
    seen = {name: 0 for name in graph.relations}
    rankings = seeds.search_scored([case.query for case in cases], depth)

    for case, ranking in zip(cases, rankings):
        if not ranking:
            continue
        rows = torch.from_numpy(specter2.rows([work_id for work_id, _score in ranking])).to(graph.device)
        hits = torch.zeros(graph.works, dtype=torch.bool, device=graph.device)
        hits[torch.from_numpy(specter2.rows(sorted(case.relevant))).to(graph.device)] = True

        cutoff = days_since_epoch(case.query.published)
        for name, relation in graph.relations.items():
            chances, linked = relation.hit_chances(rows, hits, graph.published, cutoff)
            totals[name] += float(chances[linked].sum())
            seen[name] += int(linked.sum())

    return {name: totals[name] / seen[name] if seen[name] else 0.0 for name in graph.relations}
