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
3. **Tune on `tune`.** `make ppr_sweep SPLIT=tune SLURM=1`.
   - Round 1 (plain PageRank): recall@30 0.131, against 0.244 for seed_refs and 0.114 for RRF; recall@500
     0.53–0.55, as good as the walk. Push alone matches push and walks at the top, and walks only add
     depth. `r_max` barely matters. Dropping author helps most (+0.011), then citations-heavy (+0.007)
     and alpha 0.1 (+0.004). Dropping related hurts.
   - Diagnosis: on the sample, 93% of the top 30 are the seeds themselves (81% with citations only,
     most of them works with no references, which kept all their mass). Plain PageRank leaves alpha of
     each seed's mass on the seed, while a cited work gets roughly (1 − alpha) × weight / reference
     count from each seed, so the seeds outrank everything they point to and the top 30 is a reordered
     RRF. The split over references is also what `normalize = 1` did to seed_refs (−0.094).
   - Round 2: `seed_mass` (how much of the mass a seed keeps by stopping where it starts counts toward
     its score), `seed_degree` (weight each seed by reference count^γ, undoing the first-hop split),
     and dead ends now drop their mass instead of keeping it.
   - Round 2 results: both fixes together take recall@30 from 0.131 to 0.200 (map 0.051 → 0.064);
     either alone gives under 0.165. Adding citations-heavy without author gives the best: 0.217 recall@30,
     0.079 map. Citations only gives 0.211. γ = 0.5 matches γ = 1 on recall with better map (0.073 vs
     0.064). Alpha doesn't matter.
   - Remaining gap to seed_refs (0.244): the seeds no longer vote for themselves, which was worth 0.021
     to seed_refs. Keeping their mass doesn't work with γ = 1 (`mass-0.5-degree-1` 0.179), since the
     kept mass grows with reference count. So a seed's own score is now seed_mass × alpha × its RRF
     share. A seed's vote for each reference is about (1 − alpha) × share of cites / (mean reference count)
     ≈ 0.01 × its RRF share, so seed_mass around 0.05 puts self and reference votes on equal footing.
   - Round 3: base = mass 0, γ = 1, citations-heavy without author; sweep seed_mass 0.02–0.25 and γ 0.5–0.75,
     and the learned weights (phase 4), all with push alone at `r_max` 1e-5 to save time.
   - Round 3 results: the learned weights win on every metric (recall@30 0.218 vs 0.202 for the base, map
     0.085 vs 0.068, ndcg 0.194 vs 0.164, recall@500 0.52 vs 0.41). seed_mass 0.05–0.1 adds under 0.007 and
     γ = 0.75 under 0.002; γ = 0.5 trades recall for map again. But the cheap settings cost the base 0.015
     recall@30 (0.217 at full settings in round 2), unlike plain PageRank in round 1, so they're dropped.
   - Round 4: at full settings, compare round 2's hand-set best (in `[ppr]`, so test can run while
     learning does) with the learned weights and settings (phase 4 now also learns seed_mass, γ and alpha).
     If learned wins on tune, set `relations = "learned"` in `[ppr]` and run test again.
   - Round 4 results: learned wins at the top (recall@30 0.229 vs 0.217, map 0.090 vs 0.079, ndcg 0.202 vs
     0.185) with a little less depth (recall@500 0.532 vs 0.540). On train it went 0.188 → 0.235. Learned:
     cites 0.65, related 0.16, author 0.09, keyword 0.04, funder 0.03, venue 0.02, institution 0.01, topic
     0.004, cited_by 0 (dropped); seed_mass 0.1, seed_degree 1, alpha 0.3.
4. **Learned relation weights.** A `relation_weights` step on the `train` split: start each relation's
   weight at how often one step from a seed through it lands on a true citation, then adjust one weight
   at a time (coordinate ascent on recall@30), keeping changes that help. Then do the same for the seed
   settings (seed_mass, seed_degree, alpha), so nothing in PPR is set by hand. `[ppr] relations = "learned"`
   uses them. Related work: supervised random walks (Backstrom & Leskovec, 2011). Done.
5. **Path importance and stronger checks.**
   - Report each relation's share of the score reaching the top 30 (from push).
   - Let `verify` compare against several reference methods (`rrf` and `seed_refs`).
6. **Report on test.** Freeze settings, `make baseline_eval verify SLURM=1`. Done for hand-set PPR: recall@30
   0.209 (seed_refs 0.258, RRF 0.114), recall@500 0.557, the best of any method.
7. **LambdaMART reranker** (`rerank`). Pool the top 500 of PPR and seed_refs and the top 100 of RRF, and rank
   them with LightGBM LambdaMART trained on train papers. Features: each method's rank, SPECTER2 similarity,
   citations before the query, age. Like Liu et al. (CIKM 2014), it combines text and graph feedback with
   learning-to-rank, so seed_refs and PPR become inputs instead of competitors.
   - Test results (with hand-set PPR): the best method on every metric. recall@30 0.268 (seed_refs 0.258),
     map@30 0.123 (0.118), ndcg@30 0.258 (0.249), recall@100 0.419 (0.391), recall@500 0.601 (0.557 for
     PPR), and the best long-tail recall@30 (0.171). Feature gain is mostly seed_refs' rank, then
     SPECTER2 similarity and prior citations; PPR's rank adds little.
   - Test results with learned PPR (final): PPR recall@30 0.217 (hand-set 0.209), map@30 0.082 (0.074),
     ndcg@30 0.197 (0.183), long-tail recall@30 0.147 (0.122), recall@500 0.545 (0.557). The reranker is
     unchanged within noise: recall@30 0.268, map@30 0.121, ndcg@30 0.257, recall@500 0.595.

## Not doing

- FORA+ (precomputed walks per node): the stored walks would cross works published after the query, and
  the index would take tens of GB. Query time is already fine.
- Bidirectional and exact top-k methods from the survey: they target guarantees we don't need.
