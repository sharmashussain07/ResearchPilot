"""Enhanced Research Gap Detection & Graph-Ready Relationship Builder.

Distinguishes retrieved scholarly facts from heuristic candidate interpretations.
Filters out irrelevant literature before gap detection and never fabricates
papers, DOIs, citations, or evidence passages.
"""
import logging
import re
from collections import Counter
from . import config, scholarly
from .analysis import words

logger = logging.getLogger("researchpilot.gaps")

LIMITATION_RE = re.compile(
    r"\b(limitations?|limited to|future work|remains? (?:an )?open|challenges? remain|"
    r"difficult to|fails? to|does not account|lack of|scarcity|insufficient|underexplored|rarely studied)\b",
    re.I,
)
EVAL_LIMIT_RE = re.compile(
    r"\b(external validation|generaliz(?:e|ation)|cross-?dataset|multi-?center|clinical validation|"
    r"small sample|class imbalance|overfitting|computational cost|interpretability|explainability|"
    r"ablation|statistical significance|reproducib(?:le|ility))\b",
    re.I,
)
CONFLICT_POS_RE = re.compile(r"\b(outperform|improv(?:e|es|ed)|significant gain|superior|effective)\b", re.I)
CONFLICT_NEG_RE = re.compile(r"\b(degrad(?:e|es|ed)|worse|fails? to|no significant|underperform|contradict|inconsistent)\b", re.I)
QUESTION_RE = re.compile(r"([^.!?]{25,220}\?)|(\b(?:whether|how to|remains unclear|open question)\b[^.!?]{15,180}[.])", re.I)

DATASET_PAT = re.compile(
    r"\b(ImageNet|CIFAR-?10|CIFAR-?100|MNIST|Cora|CiteSeer|PubMed|GLUE|SQuAD|COCO|MIMIC-?III|MIMIC-?IV|"
    r"WikiText|MS MARCO|PubMedQA|BioASQ|LibriSpeech|Penn Treebank|OpenImages|Kinetics|"
    r"LC25000|BreakHis|TCGA|LIDC-?IDRI|LUNA16|Camelyon(?:16|17)?|NCT-?CRC-?HE|CheXpert|MIMIC-?CXR|"
    r"ChestX-?ray14|BRATS|ISIC|Kvasir)\b"
)
METHOD_PAT = re.compile(
    r"\b(Transformer|BERT|RoBERTa|GPT|CNN|QCNN|Quantum[- ]Classical\s+Neural\s+Network|"
    r"Quantum\s+Neural\s+Network|Variational\s+Quantum\s+Circuit|VQC|Vision\s+Transformer|ViT|"
    r"Swin\s+Transformer|ResNet|DenseNet|EfficientNet|Inception|U-?Net|MobileNet|VGG|Grad-?CAM|"
    r"SHAP|LIME|LSTM|GRU|GNN|GCN|GraphSAGE|GAT|Diffusion|GAN|VAE|Random\s+Forest|XGBoost|SVM|"
    r"Reinforcement\s+Learning|Contrastive\s+Learning|Federated\s+Learning|Meta-?Learning|"
    r"Transfer\s+Learning|Self-?Supervised\s+Learning|Attention\s+Mechanism|Fine-?tuning|RAG)\b",
    re.I,
)


def _sent_hits(text: str, pattern: re.Pattern, limit: int = 2) -> list[str]:
    clean = re.sub(r"\s+", " ", text or "")
    out = []
    for s in re.split(r"(?<=[.!?])\s+", clean):
        if 25 <= len(s) <= 320 and pattern.search(s):
            out.append(s.strip())
            if len(out) >= limit:
                break
    return out


def _paper_ref(w: dict) -> dict:
    return {
        "title": w.get("title"),
        "year": w.get("year"),
        "doi": w.get("doi"),
        "url": w.get("url"),
        "source": w.get("source", "OpenAlex"),
        "relevance_score": w.get("relevance_score"),
        "inclusion_reason": w.get("inclusion_reason") or w.get("why"),
    }


def _filter_relevant_works(paper, works: list[dict]) -> tuple[list[dict], dict]:
    """Ensure only domain-relevant works enter gap detection."""
    if not works:
        return [], {"total_input": 0, "relevant_count": 0, "rejected_count": 0}

    latest = paper.versions[-1] if getattr(paper, "versions", None) else None
    meta_struct = ((latest.meta or {}).get("structured") or {}) if latest else {}
    secs = (latest.sections or {}) if latest else {}

    # If works already carry calibrated relevance_score, enforce threshold; otherwise score them now.
    if all("relevance_score" in w for w in works):
        threshold = config.MIN_PAPER_RELEVANCE_SCORE
        kept = [w for w in works if (w.get("relevance_score") or 0.0) >= threshold]
        diag = {
            "total_input": len(works),
            "relevant_count": len(kept),
            "rejected_count": len(works) - len(kept),
            "min_relevance_threshold": threshold,
        }
        return kept, diag

    kept, diag = scholarly.score_and_filter_works(
        works,
        title=paper.title,
        keywords=paper.keywords,
        abstract=paper.abstract,
        methodology=secs.get("method", "")[:1500] or meta_struct.get("methodology_summary", ""),
        problem=meta_struct.get("research_problem", ""),
        algorithms=meta_struct.get("algorithms_models") or [],
    )
    return kept, diag


def detect_gaps(paper, works: list[dict], similarity: dict | None = None) -> dict:
    """Detect structured candidate gaps from relevance-filtered scholarly literature."""
    latest = paper.versions[-1] if getattr(paper, "versions", None) else None
    meta_struct = ((latest.meta or {}).get("structured") or {}) if latest else {}
    extraction_status = (latest.meta or {}).get("extraction_status", "ok") if latest else "ok"
    paper_scope = paper.title or meta_struct.get("research_problem") or "your uploaded manuscript"

    relevant_works, filter_diag = _filter_relevant_works(paper, works)
    logger.info(
        "Gap detection for paper=%s: relevant=%d, rejected=%d",
        getattr(paper, "id", "?"),
        len(relevant_works),
        filter_diag.get("rejected_count", 0),
    )

    base_limits = (
        "Candidate research gaps are literature-based heuristic suggestions derived from retrieved titles, "
        "topics, and abstracts. They are NOT verified research gaps and do NOT prove originality."
    )

    if len(relevant_works) == 0:
        return {
            "status": "no_relevant_papers",
            "status_message": (
                "No sufficiently relevant papers were found in the retrieved literature to support gap analysis. "
                "Verify your manuscript title, abstract, and keywords, then refresh the search."
            ),
            "extraction_status": extraction_status,
            "filter_diagnostics": filter_diag,
            "relevant_papers": [],
            "candidate_gaps": [],
            "structured_gaps": [],
            "overlaps": [],
            "similarity": similarity,
            "detected_datasets": [],
            "detected_methods": [],
            "n_retrieved": 0,
            "n_relevant": 0,
            "limits": base_limits,
        }

    if len(relevant_works) < config.MIN_RELEVANT_PAPERS_FOR_GAPS:
        return {
            "status": "insufficient_evidence",
            "status_message": (
                f"Insufficient relevant literature to identify reliable candidate research gaps. "
                f"Only {len(relevant_works)} relevant paper met the relevance threshold; at least "
                f"{config.MIN_RELEVANT_PAPERS_FOR_GAPS} relevant papers are required."
            ),
            "extraction_status": extraction_status,
            "filter_diagnostics": filter_diag,
            "relevant_papers": [_paper_ref(w) for w in relevant_works],
            "candidate_gaps": [],
            "structured_gaps": [],
            "overlaps": [],
            "similarity": similarity,
            "detected_datasets": [],
            "detected_methods": [],
            "n_retrieved": len(relevant_works),
            "n_relevant": len(relevant_works),
            "limits": base_limits,
        }

    mine_text = " ".join([paper.title or "", paper.abstract or "", (latest.text[:25000] if latest else "")])
    mine_words = words(mine_text)

    topics_counter = Counter(t for w in relevant_works for t in set(w.get("topics") or []))
    dataset_hits: dict[str, list[dict]] = {}
    method_hits: dict[str, list[dict]] = {}
    limitation_ev: list[tuple[dict, str]] = []
    eval_ev: list[tuple[dict, str]] = []
    question_ev: list[tuple[dict, str]] = []
    pos_papers: list[tuple[dict, str]] = []
    neg_papers: list[tuple[dict, str]] = []

    for w in relevant_works:
        blob = f"{w.get('title', '')}. {w.get('abstract', '')}"
        ds_found = set(DATASET_PAT.findall(blob))
        for dm in re.findall(
            r"\b(?i:on|from|using|across)\s+(?:(?i:the)\s+)?([A-Z][A-Za-z0-9\-]{2,24}(?:\s+[A-Z0-9][A-Za-z0-9\-]{1,20})?)\s+"
            r"(?i:dataset|data\s*set|corpus|database|benchmark|survey|cohort|panel|archive|repository)\b",
            blob,
        ):
            ds_found.add(dm.strip())
        for ds in ds_found:
            dataset_hits.setdefault(ds, []).append(w)

        m_found = {x.lower() for x in METHOD_PAT.findall(blob)}
        for mm in re.findall(
            r"\b(?i:using|via|applying|employing)\s+(?:(?i:a|an|the)\s+)?([A-Z][A-Za-z0-9\-]{2,20}(?:\s+[A-Z0-9][A-Za-z0-9\-]{2,20})?)\b",
            blob,
        ):
            cand_m = mm.strip()
            if len(cand_m) >= 3 and cand_m.lower() not in {"the", "this", "that", "table", "figure", "section"}:
                m_found.add(cand_m.lower())
        for m in m_found:
            method_hits.setdefault(m.title() if len(m) > 4 else m.upper(), []).append(w)
        for sent in _sent_hits(w.get("abstract", ""), LIMITATION_RE, 1):
            limitation_ev.append((w, sent))
        for sent in _sent_hits(w.get("abstract", ""), EVAL_LIMIT_RE, 1):
            eval_ev.append((w, sent))
        for sent in _sent_hits(w.get("abstract", ""), QUESTION_RE, 1):
            question_ev.append((w, sent))
        p_h = _sent_hits(w.get("abstract", ""), CONFLICT_POS_RE, 1)
        n_h = _sent_hits(w.get("abstract", ""), CONFLICT_NEG_RE, 1)
        if p_h:
            pos_papers.append((w, p_h[0]))
        if n_h:
            neg_papers.append((w, n_h[0]))

    rich_gaps: list[dict] = []
    legacy_gaps: list[dict] = []

    # 1. Underexplored topics in relevant retrieved papers absent from manuscript
    for topic, count in topics_counter.most_common(12):
        tw = words(topic)
        if count >= 2 and tw and not (tw & mine_words):
            sup = [w for w in relevant_works if topic in (w.get("topics") or [])][:4]
            ev = [_paper_ref(w) for w in sup]
            opp = f"Investigate how “{topic}” connects to {paper_scope} or clarify why it is outside your scope."
            legacy_gaps.append({
                "topic": topic,
                "n_papers": count,
                "evidence": ev,
                "statement": f"{count} relevant retrieved papers are tagged “{topic}”; your manuscript text does not mention it. This may be a gap, or simply out of your scope.",
            })
            rich_gaps.append({
                "gap_title": f"Underexplored theme: {topic}",
                "gap_type": "underexplored_topic",
                "category_label": "Potential Research Gap",
                "explanation": f"{count} of {len(relevant_works)} relevant papers address “{topic}”, which is not explicitly discussed in your manuscript.",
                "why_relevant": f"Appears repeatedly across literature aligned with {paper_scope}.",
                "supporting_papers": ev,
                "evidence_passages": [f"Tagged on {w.get('title')} ({w.get('year') or 'n.d.'})" for w in sup],
                "research_opportunity": opp,
                "future_direction": opp,
                "confidence": "medium" if count >= 3 else "low",
                "limitations": "Derived from topic metadata on relevant retrieved papers; does not prove the topic is unaddressed in unretrieved literature.",
                "source_type": "heuristic_candidate_gap",
            })

    # 2. Repeated methodological limitations mentioned by researchers
    if len(limitation_ev) >= 2:
        sup_ev = [_paper_ref(w) for w, _ in limitation_ev[:4]]
        opp = "Directly benchmark or design an ablation/experiment addressing one of these recurring limitations."
        rich_gaps.append({
            "gap_title": "Repeated methodological limitations noted in prior work",
            "gap_type": "repeated_limitation",
            "category_label": "Methodological Limitation",
            "explanation": f"{len(limitation_ev)} relevant paper abstracts explicitly note limitations, open challenges, or future work needs.",
            "why_relevant": f"Directly affects the methodological assumptions and experimental design of {paper_scope}.",
            "supporting_papers": sup_ev,
            "evidence_passages": [f"“{s}” — {w.get('title')}" for w, s in limitation_ev[:4]],
            "research_opportunity": opp,
            "future_direction": opp,
            "confidence": "high" if len(limitation_ev) >= 3 else "medium",
            "limitations": "Extracted from abstract snippets only; full-text limitations sections may contain additional context.",
            "source_type": "heuristic_candidate_gap",
        })

    # 3. Evaluation & validation limitations
    if len(eval_ev) >= 2:
        sup_ev = [_paper_ref(w) for w, _ in eval_ev[:4]]
        opp = "Include external/cross-dataset validation, interpretability checks, or statistical significance testing to strengthen evaluation."
        rich_gaps.append({
            "gap_title": "Evaluation & generalization challenges in related studies",
            "gap_type": "evaluation_limitation",
            "category_label": "Evaluation Limitation",
            "explanation": f"{len(eval_ev)} relevant abstracts highlight evaluation concerns such as generalization, sample size, class imbalance, or interpretability.",
            "why_relevant": f"Addressing these evaluation criteria can differentiate {paper_scope} from prior baselines.",
            "supporting_papers": sup_ev,
            "evidence_passages": [f"“{s}” — {w.get('title')}" for w, s in eval_ev[:4]],
            "research_opportunity": opp,
            "future_direction": opp,
            "confidence": "medium" if len(eval_ev) >= 2 else "low",
            "limitations": "Identified from abstract mentions; check whether your manuscript's evaluation section already addresses them.",
            "source_type": "heuristic_candidate_gap",
        })

    # 4. Missing datasets relative to relevant work
    missing_ds = [(ds, ps) for ds, ps in dataset_hits.items() if ds.lower() not in mine_text.lower()]
    missing_ds.sort(key=lambda x: -len(x[1]))
    for ds, ps in missing_ds[:2]:
        opp = f"Evaluate cross-dataset generalization on {ds} or justify why your chosen dataset is more appropriate."
        rich_gaps.append({
            "gap_title": f"Unbenchmarked dataset: {ds}",
            "gap_type": "missing_dataset",
            "category_label": "Dataset Limitation",
            "explanation": f"{len(ps)} relevant paper(s) reference the {ds} dataset, which does not appear in your manuscript text.",
            "why_relevant": f"Testing on {ds} is a common benchmark expectation in the same domain as {paper_scope}.",
            "supporting_papers": [_paper_ref(w) for w in ps[:4]],
            "evidence_passages": [f"Dataset “{ds}” mentioned in {w.get('title')}" for w in ps[:3]],
            "research_opportunity": opp,
            "future_direction": opp,
            "confidence": "medium" if len(ps) >= 2 else "low",
            "limitations": "Checks curated benchmark names inside abstracts/titles; domain-specific private cohorts may not be listed.",
            "source_type": "heuristic_candidate_gap",
        })

    # 5. Unexplored methodologies
    missing_methods = [(m, ps) for m, ps in method_hits.items() if m.lower() not in mine_text.lower()]
    missing_methods.sort(key=lambda x: -len(x[1]))
    for m, ps in missing_methods[:2]:
        opp = f"Consider {m} as a comparative baseline or explain why your architecture is preferred."
        rich_gaps.append({
            "gap_title": f"Unexplored methodology: {m}",
            "gap_type": "unexplored_methodology",
            "category_label": "Methodological Limitation",
            "explanation": f"{len(ps)} relevant study/studies apply {m}, which is not referenced in your manuscript.",
            "why_relevant": f"Provides a direct architectural or algorithmic comparison point for {paper_scope}.",
            "supporting_papers": [_paper_ref(w) for w in ps[:4]],
            "evidence_passages": [f"Method “{m}” mentioned in {w.get('title')}" for w in ps[:3]],
            "research_opportunity": opp,
            "future_direction": opp,
            "confidence": "medium" if len(ps) >= 2 else "low",
            "limitations": "Name-based extraction may miss synonymous techniques or acronyms.",
            "source_type": "heuristic_candidate_gap",
        })

    # 6. Conflicting or mixed findings
    if pos_papers and neg_papers:
        sup = [_paper_ref(pos_papers[0][0]), _paper_ref(neg_papers[0][0])]
        opp = "Compare experimental settings and explain under which conditions each outcome holds."
        rich_gaps.append({
            "gap_title": "Potentially contrasting findings across relevant studies",
            "gap_type": "conflicting_findings",
            "category_label": "Potential Research Gap",
            "explanation": "Some relevant abstracts report improvements/outperformance while others highlight degradations, inconsistencies, or failure cases.",
            "why_relevant": f"Clarifying these conditions strengthens the motivation and positioning of {paper_scope}.",
            "supporting_papers": sup,
            "evidence_passages": [
                f"Positive claim: “{pos_papers[0][1]}” ({pos_papers[0][0].get('title')})",
                f"Cautionary claim: “{neg_papers[0][1]}” ({neg_papers[0][0].get('title')})",
            ],
            "research_opportunity": opp,
            "future_direction": opp,
            "confidence": "low",
            "limitations": "Lexical polarity matching cannot confirm true scientific contradiction; manual reading is required.",
            "source_type": "heuristic_candidate_gap",
        })

    # 7. Unanswered research questions / future directions
    if question_ev:
        opp = "Frame one of these unresolved questions explicitly in your introduction or future-work discussion."
        rich_gaps.append({
            "gap_title": "Open questions raised in relevant abstracts",
            "gap_type": "unanswered_question",
            "category_label": "Future Research Direction",
            "explanation": f"{len(question_ev)} relevant paper abstract(s) mention an open question or unclear relationship.",
            "why_relevant": f"Aligns with potential follow-up investigations for {paper_scope}.",
            "supporting_papers": [_paper_ref(w) for w, _ in question_ev[:3]],
            "evidence_passages": [f"“{s}” — {w.get('title')}" for w, s in question_ev[:3]],
            "research_opportunity": opp,
            "future_direction": opp,
            "confidence": "low",
            "limitations": "Abstract questions may already be answered in the body of the cited papers.",
            "source_type": "heuristic_candidate_gap",
        })

    # 8. Combination opportunities
    top_methods = sorted(method_hits.items(), key=lambda x: -len(x[1]))[:4]
    if len(top_methods) >= 2:
        (m1, p1), (m2, p2) = top_methods[0], top_methods[1]
        ids1, ids2 = {w.get("id") for w in p1}, {w.get("id") for w in p2}
        if not (ids1 & ids2):
            opp = f"Explore whether integrating {m1} with {m2} addresses tradeoffs seen in either approach alone."
            rich_gaps.append({
                "gap_title": f"Potential combination: {m1} + {m2}",
                "gap_type": "combination_opportunity",
                "category_label": "Future Research Direction",
                "explanation": f"Both {m1} and {m2} appear in your relevant literature set, yet no retrieved abstract combines them together.",
                "why_relevant": f"Suggests a concrete hybrid research direction relevant to {paper_scope}.",
                "supporting_papers": [_paper_ref(p1[0]), _paper_ref(p2[0])],
                "evidence_passages": [
                    f"{m1} used in {p1[0].get('title')}",
                    f"{m2} used in {p2[0].get('title')}",
                ],
                "research_opportunity": opp,
                "future_direction": opp,
                "confidence": "low",
                "limitations": "Co-occurrence is checked only across retrieved titles/abstracts.",
                "source_type": "heuristic_candidate_gap",
            })

    # Lexical overlaps (preserved for backward compatibility)
    mine_abs = words((paper.title or "") + " " + (paper.abstract or ""))
    overlaps = []
    for w in relevant_works:
        theirs = words((w.get("title") or "") + " " + (w.get("abstract") or ""))
        j = len(mine_abs & theirs) / max(1, len(mine_abs | theirs))
        if j >= 0.2:
            overlaps.append({
                "title": w.get("title"),
                "url": w.get("url"),
                "year": w.get("year"),
                "overlap": round(j, 2),
                "shared_terms": sorted(mine_abs & theirs, key=len, reverse=True)[:8],
            })
    overlaps.sort(key=lambda x: -x["overlap"])

    return {
        "status": "ok",
        "status_message": "",
        "extraction_status": extraction_status,
        "domain_profile": meta_struct.get("domain_profile") or {},
        "filter_diagnostics": filter_diag,
        "relevant_papers": [_paper_ref(w) for w in relevant_works[:12]],
        "candidate_gaps": legacy_gaps[:6],
        "structured_gaps": rich_gaps[:10],
        "overlaps": overlaps[:6],
        "similarity": similarity,
        "detected_datasets": sorted(dataset_hits.keys()),
        "detected_methods": sorted(method_hits.keys()),
        "n_retrieved": len(relevant_works),
        "n_relevant": len(relevant_works),
        "limits": base_limits,
    }


def build_relationship_graph(paper, works: list[dict], gap_data: dict) -> dict:
    """Return graph-ready JSON connecting manuscript, papers, topics, datasets, methods, and candidate gaps."""
    nodes: dict[str, dict] = {}
    edges: list[dict] = []

    def add_node(nid: str, ntype: str, label: str, **meta):
        if nid not in nodes:
            nodes[nid] = {"id": nid, "type": ntype, "label": label, **meta}

    ms_id = f"manuscript:{paper.id}"
    add_node(ms_id, "manuscript", paper.title or "(Untitled manuscript)")

    for w in works[:20]:
        pid = f"paper:{w.get('id')}"
        add_node(pid, "paper", w.get("title") or "(untitled)", year=w.get("year"), url=w.get("url"), doi=w.get("doi"), source=w.get("source", "OpenAlex"))
        edges.append({"source": ms_id, "target": pid, "relation": "related_to"})
        for t in (w.get("topics") or [])[:3]:
            tid = f"topic:{t.lower()}"
            add_node(tid, "topic", t)
            edges.append({"source": pid, "target": tid, "relation": "tagged_with"})
        blob = f"{w.get('title', '')}. {w.get('abstract', '')}"
        for ds in set(DATASET_PAT.findall(blob)):
            did = f"dataset:{ds.lower()}"
            add_node(did, "dataset", ds)
            edges.append({"source": pid, "target": did, "relation": "uses_dataset"})
        for m in set(x.lower() for x in METHOD_PAT.findall(blob)):
            label = m.title() if len(m) > 4 else m.upper()
            mid = f"method:{m}"
            add_node(mid, "method", label)
            edges.append({"source": pid, "target": mid, "relation": "uses_method"})

    for idx, g in enumerate(gap_data.get("structured_gaps", [])[:8]):
        gid = f"gap:{idx}"
        add_node(gid, "gap", g.get("gap_title", f"Gap {idx + 1}"), gap_type=g.get("gap_type"), confidence=g.get("confidence"))
        edges.append({"source": ms_id, "target": gid, "relation": "candidate_gap"})
        for sp in g.get("supporting_papers") or []:
            # Link to matching paper node by URL/title if present
            match_node = next((nid for nid, n in nodes.items() if n["type"] == "paper" and (n.get("url") == sp.get("url") or n.get("label") == sp.get("title"))), None)
            if match_node:
                edges.append({"source": gid, "target": match_node, "relation": "supported_by"})

    node_list = list(nodes.values())
    counts = dict(Counter(n["type"] for n in node_list))
    return {
        "nodes": node_list,
        "edges": edges,
        "counts": counts,
        "note": "Graph relationships combine retrieved scholarly metadata with heuristic candidate-gap links.",
    }
