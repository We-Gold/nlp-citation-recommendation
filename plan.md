# Approximate heterogeneous personalized PageRank (PPR) over multiple seeds

Method: FORA-style approximate PPR ("Efficient Algorithms for Personalized PageRank Computation: A Survey"):
forward push for the nearby hops, then Monte Carlo random walks from the leftover mass. It runs over the
heterogeneous graph (works linked by citations, related works, and shared authors, institutions, venues,
topics, keywords and funders), personalized to the top RRF seeds weighted by their RRF scores.

## Why

- seed_refs, a hand-coded one-to-two-hop vote, beats the walk by about 0.1 recall@30: most of the signal
  sits within two hops of the seeds.
- The walk finds many citations (recall@500 0.544) but ranks them poorly, since a few thousand walks
  spread over ~150k works give each candidate only a handful of visits.
- Forward push computes the nearby mass exactly, and walks only estimate what's left, so PPR should rank
  like seed_refs and reach like the walk, using one principled score instead of hand-written rules.

## Definition

- Personalization: the top `seeds` RRF results, weighted by RRF score.
- From a work, a walk stops with probability `alpha`. Otherwise it picks a relation by its weight among
  those the work has visible links through, then a linked work uniformly. Entity relations pass through
  an author, venue and so on to a work that shares it.
- Leakage: only works published before the query are reachable. Each work's list of linked works (and
  each entity's list of works) is stored oldest first, so the visible part is a prefix found by binary search.
- FORA: push until every node's residual is below `r_max` × its link count, then run
  ⌈`walks` × r(v) / Σr⌉ walks from each node v with residual r(v), adding r(v) / (walks from v) where each walk stops.
- Runs in PyTorch, on the GPU when there is one.

## Phases

1. **Date-ordered graph.** Order every list of linked works by publication date in `build_graph`
   (one graph rebuild). Done.
2. **PPR method.** `retrieval/ppr.py` (push and walks), `PprStep`, `[ppr]` config, `ppr_sweep`, Make
   targets on the GPU partition, README. Done.
3. **Tune on `tune`.** `make ppr_sweep SPLIT=tune SLURM=1`:
   - push only vs. push and walks; `alpha`; `r_max`; walk budget
   - citations only vs. all relations; drop-one-relation ablations
   - Check: citations-only push should roughly match seed_refs with co-citation.
4. **Learned relation weights.** A `relation_weights` step on the `train` split: start each relation's
   weight at how often a seed's link through it is a true citation, then adjust one weight at a time
   (coordinate ascent on recall@30), keeping changes that help. `[ppr] relations = "learned"` uses them.
   Related work: supervised random walks (Backstrom & Leskovec, 2011).
5. **Path importance and stronger checks.**
   - Report each relation's share of the score reaching the top 30 (from push).
   - Let `verify` compare against several reference methods (`rrf` and `seed_refs`).
   - Variant weighting each seed by (reference count)^γ, since splitting a seed's mass evenly over long
     reference lists hurt seed_refs (`normalize = 1` cost 0.094 recall@30).
6. **Report on test.** Freeze settings, `make baseline_eval verify SLURM=1`. The PPR score also becomes a
   feature for the LambdaMART reranker.

## Not doing

- FORA+ (precomputed walks per node): the stored walks would cross works published after the query, and
  the index would take tens of GB. Query time is already fine.
- Bidirectional and exact top-k methods from the survey: they target guarantees we don't need.
