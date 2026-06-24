"""
Benchmarks ChromaDB retrieval: naive sequential single-queries vs a single
batched multi-query call.

Methodology, written down so the resulting number is defensible:

1. We isolate the *query/index layer* from embedding inference time. The
   embedding model (all-MiniLM-L6-v2) takes the same total time to embed N
   query strings whether you then issue N separate DB calls or 1 batched
   DB call -- so embedding time is constant across both arms and isn't
   what "optimizing vector database queries" refers to. We benchmark with
   pre-computed query vectors to measure the database call pattern itself.

2. The real vault (data/rbi_vault) had 28 chunks at the time this was
   built -- too small for the per-call overhead this optimization targets
   to show up clearly, and too small to represent the "high-volume
   analytical workloads" the original claim referenced. We scale up: the
   28 real embeddings are used as seed vectors, and a synthetic corpus is
   built by sampling a real seed vector and adding small Gaussian noise,
   producing vectors with realistic norm/distribution (not pure random
   noise, which would behave differently in similarity search than real
   text embeddings do). This is a synthetic load-test corpus, not real
   regulatory text -- that's the honest description of what it is.

3. Two query patterns are timed across multiple trials for a stable mean:
     a) NAIVE:   loop over N query vectors, calling collection.query()
                 once per vector (n_results=3 each time)
     b) BATCHED: a single collection.query() call with all N query
                 vectors passed in query_embeddings at once
   Both return identical results -- this changes *how* the results are
   fetched, not what's fetched, so it's a fair comparison.

Run: python3 benchmarks/benchmark_retrieval.py
"""

import random
import statistics
import time

import chromadb


def build_synthetic_corpus(real_embeddings, target_size, seed=42):
    rng = random.Random(seed)
    dim = len(real_embeddings[0])
    synthetic = []
    for i in range(target_size):
        base = rng.choice(real_embeddings)
        noisy = [v + rng.gauss(0, 0.02) for v in base]
        synthetic.append(noisy)
    return synthetic


def time_naive(collection, query_vectors, n_results=3):
    start = time.perf_counter()
    for vec in query_vectors:
        collection.query(query_embeddings=[vec], n_results=n_results)
    return time.perf_counter() - start


def time_batched(collection, query_vectors, n_results=3):
    start = time.perf_counter()
    collection.query(query_embeddings=query_vectors, n_results=n_results)
    return time.perf_counter() - start


def run_benchmark(corpus_size=5000, n_queries=50, trials=5):
    print(f"Loading real embeddings from data/rbi_vault ...")
    real_client = chromadb.PersistentClient(path="./data/rbi_vault")
    real_coll = real_client.get_collection(name="regulatory_updates")
    real_data = real_coll.get(include=["embeddings"])
    real_embeddings = [list(e) for e in real_data["embeddings"]]
    print(f"  {len(real_embeddings)} real vectors loaded (dim={len(real_embeddings[0])})")

    print(f"Building synthetic load-test corpus ({corpus_size} vectors, seeded from real embeddings) ...")
    synthetic_vectors = build_synthetic_corpus(real_embeddings, corpus_size)

    bench_client = chromadb.EphemeralClient()
    bench_coll = bench_client.get_or_create_collection(name=f"benchmark_corpus_{corpus_size}_{n_queries}")
    batch_size = 500
    ids = [f"vec_{i}" for i in range(len(synthetic_vectors))]
    for i in range(0, len(synthetic_vectors), batch_size):
        bench_coll.add(
            ids=ids[i:i + batch_size],
            embeddings=synthetic_vectors[i:i + batch_size],
        )
    print(f"  Indexed {bench_coll.count()} vectors into benchmark collection.\n")

    query_vectors = build_synthetic_corpus(real_embeddings, n_queries, seed=99)

    naive_times = []
    batched_times = []
    for t in range(trials):
        naive_times.append(time_naive(bench_coll, query_vectors))
        batched_times.append(time_batched(bench_coll, query_vectors))

    naive_mean = statistics.mean(naive_times)
    batched_mean = statistics.mean(batched_times)
    speedup = naive_mean / batched_mean if batched_mean else float("inf")

    print(f"Corpus size: {corpus_size} vectors | Queries per trial: {n_queries} | Trials: {trials}\n")
    print(f"{'Pattern':<12} {'Mean (s)':>10} {'Stdev (s)':>10} {'Min (s)':>10} {'Max (s)':>10}")
    print(f"{'Naive':<12} {naive_mean:>10.4f} {statistics.stdev(naive_times):>10.4f} "
          f"{min(naive_times):>10.4f} {max(naive_times):>10.4f}")
    print(f"{'Batched':<12} {batched_mean:>10.4f} {statistics.stdev(batched_times):>10.4f} "
          f"{min(batched_times):>10.4f} {max(batched_times):>10.4f}")
    print(f"\nSpeedup (naive / batched): {speedup:.2f}x")

    return {
        "corpus_size": corpus_size,
        "n_queries": n_queries,
        "trials": trials,
        "naive_mean_s": naive_mean,
        "batched_mean_s": batched_mean,
        "speedup": speedup,
    }


if __name__ == "__main__":
    run_benchmark()
