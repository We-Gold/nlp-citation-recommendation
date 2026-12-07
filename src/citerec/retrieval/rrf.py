from citerec.retrieval.base import Query, Retriever

#sort works by the fused score and break ties by work_id
def top_works(scores: dict[str, float], depth: int) -> list[tuple[str, float]]:

    ranked = list(scores)
    ranked.sort(key=lambda work_id: (-scores[work_id], work_id))
    return [(work_id, scores[work_id]) for work_id in ranked[:depth]]


class RrfRetriever(Retriever):

    name = "rrf"

    def __init__(self, sources: list[Retriever], k: int, candidate_depth: int):
        self.sources = sources
        self.k = k
        self.candidate_depth = candidate_depth

    def search(self, queries: list[Query], depth: int) -> list[list[str]]:
        return [[work_id for work_id, _score in ranking] for ranking in self.search_scored(queries, depth)]

    # Same as search, but keeps each work's fused score
    def search_scored(self, queries: list[Query], depth: int) -> list[list[tuple[str, float]]]:
        # Search the whole batch with each source
        source_rankings = []
        for source in self.sources:
            source_rankings.append(source.search(queries, self.candidate_depth))

        fused = []
        for query_index in range(len(queries)):
            scores: dict[str, float] = {}

            # Add up each work's score across sources
            for rankings in source_rankings:
                ranking = rankings[query_index]
                for position in range(len(ranking)):
                    work_id = ranking[position]
                    rank = position + 1
                    scores[work_id] = scores.get(work_id, 0.0) + 1.0 / (self.k + rank)

            fused.append(top_works(scores, depth))
        return fused
