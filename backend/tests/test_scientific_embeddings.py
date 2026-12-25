"""Tests and 30-query synthetic scientific retrieval benchmark for SPECTER2 ONNX."""
from __future__ import annotations

import math
import time
import numpy as np
import pytest

from app import config, embeddings, matching, scholarly, scientific_embeddings
from app.db import SessionLocal


@pytest.fixture(autouse=True)
def _restore_sci_config(monkeypatch):
    yield
    monkeypatch.setattr(config, "SCIENTIFIC_EMBEDDINGS_ENABLED", True)
    scientific_embeddings.clear_memory_cache()


def test_offline_cosine_guards_and_disabled_fallback(monkeypatch):
    # Empty, NaN, Inf, and dimension-mismatch safety
    assert scientific_embeddings.cosine_similarity([], []) == 0.0
    assert scientific_embeddings.cosine_similarity(None, [1.0, 0.0]) == 0.0
    assert scientific_embeddings.cosine_similarity([1.0, float("nan")], [1.0, 0.0]) == 0.0
    assert scientific_embeddings.cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0]) == 0.0

    monkeypatch.setattr(config, "SCIENTIFIC_EMBEDDINGS_ENABLED", False)
    scientific_embeddings.unload_model()
    res = scientific_embeddings.embed_document("Graph Neural Networks", "Message passing on graphs.")
    assert res.vector is None
    assert res.active_runtime == "unavailable"
    assert res.input_coverage == "title+abstract"


def test_real_specter2_inference_normalization_and_coverage():
    scientific_embeddings.unload_model()
    r1 = scientific_embeddings.embed_document(
        "Attention Is All You Need",
        "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks.",
    )
    assert r1.error is None
    assert r1.active_runtime == "onnxruntime-cpu"
    assert r1.model_name == "allenai/specter2_base"
    assert r1.adapter_name == "allenai/specter2"
    assert r1.dim == 768
    assert r1.vector is not None and r1.vector.shape == (768,)
    assert abs(float(np.linalg.norm(r1.vector)) - 1.0) < 1e-4
    assert r1.input_coverage == "title+abstract"
    assert r1.truncated is False

    # Missing abstract -> title_only without fabrication
    r_title = scientific_embeddings.embed_document("Soil Moisture Estimation Using SAR Imagery", "")
    assert r_title.vector is not None
    assert r_title.input_coverage == "title_only"

    # Truncation reporting for > 512 tokens
    long_abs = " ".join(["transformers"] * 650)
    r_long = scientific_embeddings.embed_document("Long Paper", long_abs)
    assert r_long.vector is not None
    assert r_long.truncated is True


def test_specter2_similarity_ranking_and_persistent_cache():
    db = SessionLocal()
    try:
        scientific_embeddings.invalidate_specter2_cache(db)
        q_title = "Deep Learning for Automated Chest X-Ray Pneumonia Detection"
        q_abs = "We train convolutional neural networks on pediatric chest radiographs to detect bacterial and viral pneumonia."

        works = [
            {
                "id": "w1",
                "title": "Convolutional Neural Networks for Thoracic Radiograph Pneumonia Classification",
                "abstract": "Pediatric chest X-ray classification using residual networks achieves high sensitivity for pneumonia screening.",
                "doi": "10.1000/pneumonia1",
            },
            {
                "id": "w2",
                "title": "Transformer-Based Stock Volatility Forecasting in Emerging Markets",
                "abstract": "We forecast equity volatility using limit order book features and macroeconomic indicators.",
                "doi": "10.1000/finance1",
            },
        ]
        ranked, diag = scientific_embeddings.rerank_works_by_specter2(q_title, q_abs, works, db=db)
        assert diag["used"] is True
        assert ranked[0]["id"] == "w1"
        assert ranked[0]["specter2_similarity"] > ranked[1]["specter2_similarity"]

        # Warm cache hit check
        ranked_warm, diag_warm = scientific_embeddings.rerank_works_by_specter2(q_title, q_abs, works, db=db)
        assert diag_warm["cache_hits"] == len(works)
        assert ranked_warm[0]["specter2_similarity"] == ranked[0]["specter2_similarity"]

        # Venue semantic alignment
        va = matching.semantic_venue_alignment(q_title, q_abs, works[:1], db=db)
        assert va["used"] is True
        assert va["mean_similarity"] > 0.5
    finally:
        scientific_embeddings.invalidate_specter2_cache(db)
        db.close()


def test_scholarly_and_status_integration():
    st = embeddings.engine_status()
    assert "scientific_embeddings" in st
    assert st["scientific_embeddings"]["configured_model"] == "allenai/specter2_base"
    assert st["scientific_embeddings"]["configured_adapter"] == "allenai/specter2"

    works = [
        {
            "id": "oa1",
            "title": "Histopathology Lung Cancer Classification with Attention",
            "abstract": "We classify lung adenocarcinoma and squamous cell carcinoma slides on LC25000.",
            "topics": ["lung cancer", "histopathology"],
            "sources": ["OpenAlex"],
        },
        {
            "id": "oa2",
            "title": "Blockchain E-Voting Protocol with Neural Verification",
            "abstract": "Secure electronic voting ballots using convolutional verification.",
            "topics": ["e-voting", "blockchain"],
            "sources": ["OpenAlex"],
        },
    ]
    kept, diag = scholarly.score_and_filter_works(
        works,
        "Attention CNN for Lung Histopathology",
        ["lung", "histopathology", "cancer"],
        "We classify lung cancer histopathology images on LC25000.",
    )
    assert len(kept) >= 1
    assert kept[0]["id"] == "oa1"


# ── Separate 30-Query Synthetic Multi-Discipline Retrieval Benchmark ─────────
# Clearly labeled synthetic evaluation collection (not used in production).
_DISCIPLINE_TEMPLATES = [
    ("AI", "Retrieval-Augmented Generation for Clinical Question Answering", "Combining dense passage retrieval with large language models reduces hallucination in medical QA.", "Dense Retrieval and LLM Grounding in Medical QA", "Hybrid dense-sparse retrieval improves factual accuracy for clinical question answering.", "Supply Chain Inventory Optimization with Genetic Algorithms", "Metaheuristic inventory routing for multi-echelon retail warehouses."),
    ("Healthcare", "Early Sepsis Prediction from ICU Vital Signs Using Temporal Attention", "Continuous heart rate and lactate trajectories predict septic shock 6 hours before onset.", "Temporal Deep Learning for Intensive Care Sepsis Forecasting", "Attention over hourly ICU vitals enables early warning of sepsis.", "Concrete Crack Width Measurement via Unmanned Aerial Vehicles", "Drone photogrammetry detects bridge deck fractures."),
    ("Agriculture", "Soil Moisture Estimation from Sentinel-1 SAR Backscatter", "Dual-polarization synthetic aperture radar retrieves root-zone soil moisture across croplands.", "Radar Remote Sensing of Agricultural Soil Water Content", "C-band SAR backscatter inversion estimates field-scale soil moisture.", "Quantum Key Distribution Over Optical Fiber Networks", "Entanglement-based photon protocols secure metropolitan fiber links."),
    ("Civil Engineering", "Seismic Fragility Curves for Reinforced Concrete Bridges", "Incremental dynamic analysis quantifies collapse probability under near-fault ground motions.", "Earthquake Vulnerability Assessment of RC Highway Overpasses", "Nonlinear time-history simulations derive seismic fragility for concrete piers.", "Cognitive Behavioral Therapy for Adolescent Insomnia", "Randomized trial of sleep restriction and stimulus control in teenagers."),
    ("Mechanical Engineering", "Topology Optimization of Lattice Heat Exchangers for Additive Manufacturing", "Triply periodic minimal surfaces maximize convective heat transfer while reducing pressure drop.", "Additive-Manufactured Gyroid Heat Sinks Thermal Performance", "Laser powder bed fusion lattice structures enhance heat exchanger efficiency.", "Postcolonial Epistolary Aesthetics in Twentieth-Century Fiction", "Archival letters reshape narrative voice in modernist novels."),
    ("Environmental Science", "Coastal Mangrove Carbon Sequestration Under Sea-Level Rise", "Sediment core dating measures blue carbon burial rates across tropical estuaries.", "Blue Carbon Storage Dynamics in Tropical Mangrove Forests", "Radiometric sediment profiles quantify organic carbon accumulation in mangroves.", "Corporate Board Gender Diversity and ESG Disclosure", "Panel regression links board composition to sustainability reporting."),
    ("Management", "Algorithmic Pricing and Tacit Collusion in E-Commerce Platforms", "Reinforcement learning pricing agents converge to supra-competitive margins without explicit communication.", "Autonomous Pricing Bots and Market Competition Dynamics", "Q-learning retail pricing algorithms sustain elevated markups in repeated markets.", "CRISPR-Cas9 Base Editing in Rice Blast Resistance", "Targeted mutagenesis confers durable fungal immunity in Oryza sativa."),
    ("Psychology", "Working Memory Load Effects on Moral Dilemma Judgments", "Dual-task cognitive load reduces utilitarian choices in sacrificial moral scenarios.", "Cognitive Load and Dual-Process Moral Reasoning", "Concurrent memory tasks shift moral decision-making toward deontological judgments.", "Lithium-Sulfur Battery Cathode Sulfur Encapsulation", "Porous carbon hosts suppress polysulfide shuttling in Li-S cells."),
    ("Literature", "Digital Stylometry of Anonymous Nineteenth-Century Periodicals", "Burrows Delta and function-word frequencies attribute unsigned Victorian essays.", "Computational Authorship Attribution for Victorian Magazines", "Lexical frequency vectors identify uncredited nineteenth-century journalists.", "Fluid-Structure Interaction in Offshore Wind Turbine Blades", "Aeroelastic coupling predicts blade tip deflection under turbulent gusts."),
    ("Social Sciences", "Urban Transit Accessibility and Low-Income Employment Mobility", "Natural experiment of light-rail expansion shows increased job retention in peripheral neighborhoods.", "Public Rail Infrastructure and Labor Market Access", "Quasi-experimental transit analysis links commuter rail access to employment gains.", "Protein Folding Kinetics via Coarse-Grained Molecular Dynamics", "Implicit-solvent simulations capture millisecond folding pathways."),
]


def _build_30_query_collection() -> tuple[list[dict], list[dict]]:
    """Build 30 queries (across 10 disciplines x 3 challenging variants) and candidate corpus."""
    corpus: list[dict] = []
    queries: list[dict] = []
    cid = 0
    for idx, (disc, qt, qa, rt, ra, ut, ua) in enumerate(_DISCIPLINE_TEMPLATES):
        rel_id = f"doc_{cid}"; cid += 1
        corpus.append({"id": rel_id, "title": rt, "abstract": ra, "discipline": disc})
        # Variant 2: title-only (missing abstract) relevant doc
        rel_title_only_id = f"doc_{cid}"; cid += 1
        corpus.append({"id": rel_title_only_id, "title": rt + " (Extended Study)", "abstract": "", "discipline": disc})
        # Unrelated doc
        unrel_id = f"doc_{cid}"; cid += 1
        corpus.append({"id": unrel_id, "title": ut, "abstract": ua, "discipline": "Other"})
        # Keyword-trap doc (shares generic ML/study words but different problem)
        trap_id = f"doc_{cid}"; cid += 1
        corpus.append({
            "id": trap_id,
            "title": f"Deep Learning and Attention Benchmark for {ut}",
            "abstract": f"We evaluate neural network baselines and attention layers on {ua}",
            "discipline": "Trap",
        })

        # Query 1: exact-discipline standard query
        queries.append({"qid": f"q_{idx}_std", "discipline": disc, "title": qt, "abstract": qa, "relevant": {rel_id, rel_title_only_id}})
        # Query 2: paraphrased terminology query (different wording, same meaning)
        queries.append({"qid": f"q_{idx}_para", "discipline": disc, "title": f"Investigation of {qt.lower()}", "abstract": qa.replace("reduces", "mitigates").replace("predict", "forecast"), "relevant": {rel_id, rel_title_only_id}})
        # Query 3: title-only query
        queries.append({"qid": f"q_{idx}_title", "discipline": disc, "title": qt, "abstract": "", "relevant": {rel_id, rel_title_only_id}})

    return queries, corpus


def _eval_ranking(ranked_ids: list[str], relevant: set[str]) -> tuple[float, float, float, float]:
    p5 = len([d for d in ranked_ids[:5] if d in relevant]) / 5.0
    r10 = len([d for d in ranked_ids[:10] if d in relevant]) / max(1, len(relevant))
    mrr = 0.0
    for rank, d in enumerate(ranked_ids, 1):
        if d in relevant:
            mrr = 1.0 / rank
            break
    dcg = sum((1.0 / math.log2(rank + 1)) for rank, d in enumerate(ranked_ids[:10], 1) if d in relevant)
    idcg = sum((1.0 / math.log2(rank + 1)) for rank in range(1, min(10, len(relevant)) + 1))
    ndcg10 = dcg / idcg if idcg > 0 else 0.0
    return p5, r10, mrr, ndcg10


def _hashed_vec(text: str) -> np.ndarray:
    import hashlib, re
    from collections import Counter
    counts = Counter(re.findall(r"[a-z0-9]{2,}", (text or "").lower()))
    vec = np.zeros(256, dtype=np.float32)
    for tok, cnt in counts.items():
        vec[int(hashlib.sha256(tok.encode()).hexdigest(), 16) % 256] += cnt
    n = float(np.linalg.norm(vec))
    return vec / n if n else vec


def test_30_query_scientific_retrieval_benchmark():
    import psutil
    queries, corpus = _build_30_query_collection()
    assert len(queries) == 30

    corpus_texts = [f"{d['title']}. {d['abstract']}".strip() for d in corpus]
    corpus_ids = [d["id"] for d in corpus]

    # A. TF-IDF cosine
    t0 = time.perf_counter()
    tfidf_metrics = []
    for q in queries:
        qt = f"{q['title']}. {q['abstract']}".strip()
        sims = embeddings._tfidf_pairwise([qt], corpus_texts)[0]
        order = [corpus_ids[i] for i in np.argsort(-sims)]
        tfidf_metrics.append(_eval_ranking(order, q["relevant"]))
    t_tfidf = time.perf_counter() - t0

    # B. Hashed-vector 256-dim fallback
    t1 = time.perf_counter()
    c_hash = [_hashed_vec(t) for t in corpus_texts]
    hash_metrics = []
    for q in queries:
        qv = _hashed_vec(f"{q['title']}. {q['abstract']}".strip())
        sims = np.array([scientific_embeddings.cosine_similarity(qv, cv) for cv in c_hash])
        order = [corpus_ids[i] for i in np.argsort(-sims)]
        hash_metrics.append(_eval_ranking(order, q["relevant"]))
    t_hash = time.perf_counter() - t1

    # C. SPECTER2 cold (uncached) + warm (cached)
    scientific_embeddings.unload_model()
    scientific_embeddings.clear_memory_cache()
    t_cold0 = time.perf_counter()
    c_res_cold = scientific_embeddings.embed_documents(corpus, db=None)
    t_cold_corpus = time.perf_counter() - t_cold0
    q_res_cold = scientific_embeddings.embed_documents(queries, db=None)
    t_cold_total = time.perf_counter() - t_cold0

    # Warm timing (cached)
    t_warm0 = time.perf_counter()
    c_res_warm = scientific_embeddings.embed_documents(corpus, db=None)
    q_res_warm = scientific_embeddings.embed_documents(queries, db=None)
    t_warm_total = time.perf_counter() - t_warm0

    c_vecs = [r.vector for r in c_res_cold]
    specter_metrics = []
    hybrid_metrics = []
    for qi, q in enumerate(queries):
        qv = q_res_cold[qi].vector
        qt = f"{q['title']}. {q['abstract']}".strip()
        tf_sims = embeddings._tfidf_pairwise([qt], corpus_texts)[0]
        sp_sims = np.array([scientific_embeddings.cosine_similarity(qv, cv) for cv in c_vecs])
        hy_sims = 0.7 * sp_sims + 0.3 * tf_sims
        specter_metrics.append(_eval_ranking([corpus_ids[i] for i in np.argsort(-sp_sims)], q["relevant"]))
        hybrid_metrics.append(_eval_ranking([corpus_ids[i] for i in np.argsort(-hy_sims)], q["relevant"]))

    def _avg(ms):
        arr = np.mean(ms, axis=0)
        return {"P@5": round(float(arr[0]), 4), "R@10": round(float(arr[1]), 4), "MRR": round(float(arr[2]), 4), "nDCG@10": round(float(arr[3]), 4)}

    st = scientific_embeddings.scientific_status()
    cpu_pct = psutil.cpu_percent(interval=0.05)
    print("\n=== 30-QUERY SCIENTIFIC RETRIEVAL BENCHMARK ===")
    print(f"Model: {st['active_model']}+{st['active_adapter']} | Runtime: {st['inference_runtime']} | Quant: {st['quantization']} | Load: {st['load_time_ms']}ms | Peak RSS: {st['peak_rss_mb']} MB | CPU%: {cpu_pct}")
    print(f"Cold corpus (40 docs) + 30 queries: {t_cold_total:.3f}s (corpus={t_cold_corpus:.3f}s, ~{t_cold_corpus/len(corpus)*1000:.1f}ms/paper) | Warm cached: {t_warm_total:.4f}s")
    print(f"TF-IDF       : {_avg(tfidf_metrics)} | time={t_tfidf:.3f}s")
    print(f"Hashed-256   : {_avg(hash_metrics)} | time={t_hash:.3f}s")
    print(f"SPECTER2     : {_avg(specter_metrics)}")
    print(f"Hybrid       : {_avg(hybrid_metrics)}")

    m_sp = _avg(specter_metrics)
    m_tf = _avg(tfidf_metrics)
    assert m_sp["MRR"] >= m_tf["MRR"]
    assert m_sp["nDCG@10"] >= 0.85
