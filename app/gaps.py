"""Enhanced Research Gap Detection & Graph-Ready Relationship Builder.

Distinguishes retrieved scholarly facts from heuristic candidate interpretations.
Never fabricates papers, DOIs, citations, or evidence passages.
"""
import re
from collections import Counter
from .analysis import words

LIMITATION_RE = re.compile(
    r"\b(limitations?|limited to|future work|remains? (?:an )?open|challenges? remain|"
    r"difficult to|fails? to|does not account|lack of|scarcity|insufficient|underexplored|rarely studied)\b",
    re.I,
)
CONFLICT_POS_RE = re.compile(r"\b(outperform|improv(?:e|es|ed)|significant gain|superior|effective)\b", re.I)
CONFLICT_NEG_RE = re.compile(r"\b(degrad(?:e|es|ed)|worse|fails? to|no significant|underperform|contradict|inconsistent)\b", re.I)
QUESTION_RE = re.compile(r"([^.!?]{25,220}\?)|(\b(?:whether|how to|remains unclear|open question)\b[^.!?]{15,180}[.])", re.I)

DATASET_PAT = re.compile(
    r"\b(ImageNet|CIFAR-?10|CIFAR-?100|MNIST|Cora|CiteSeer|PubMed|GLUE|SQuAD|COCO|MIMIC-?III|MIMIC-?IV|"
    r"WikiText|MS MARCO|PubMedQA|BioASQ|LibriSpeech|Penn Treebank|OpenImages|Kinetics)\b"
)
METHOD_PAT = re.compile(
    r"\b(Transformer|BERT|RoBERTa|GPT|CNN|ResNet|LSTM|GRU|GNN|GCN|GraphSAGE|GAT|"
    r"Diffusion|GAN|VAE|Random Forest|XGBoost|SVM|Reinforcement Learning|Contrastive Learning|"
    r"Federated Learning|Meta-Learning|Transfer Learning|Attention Mechanism|Fine-tuning|RAG)\b",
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
    }


def detect_gaps(paper, works: list[dict], similarity: dict | None = None) -> dict:
    """Detect structured candidate gaps across 7 research gap categories."""
    mine_text = " ".join([paper.title or "", paper.abstract or "", paper.versions[-1].text[:25000]])
    mine_words = words(mine_text)

    topics_counter = Counter(t for w in works for t in set(w.get("topics") or []))
    dataset_hits: dict[str, list[dict]] = {}
    method_hits: dict[str, list[dict]] = {}
    limitation_ev: list[tuple[dict, str]] = []
    question_ev: list[tuple[dict, str]] = []
    pos_papers: list[tuple[dict, str]] = []
    neg_papers: list[tuple[dict, str]] = []

    for w in works:
        blob = f"{w.get('title', '')}. {w.get('abstract', '')}"
        for ds in set(DATASET_PAT.findall(blob)):
            dataset_hits.setdefault(ds, []).append(w)
        for m in set(x.lower() for x in METHOD_PAT.findall(blob)):
            method_hits.setdefault(m.title() if len(m) > 4 else m.upper(), []).append(w)
        for sent in _sent_hits(w.get("abstract", ""), LIMITATION_RE, 1):
            limitation_ev.append((w, sent))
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

    # 1. Underexplored topics in retrieved papers absent from manuscript
    for topic, count in topics_counter.most_common(12):
        tw = words(topic)
        if count >= 2 and tw and not (tw & mine_words):
            sup = [w for w in works if topic in (w.get("topics") or [])][:4]
            ev = [_paper_ref(w) for w in sup]
            legacy_gaps.append({
                "topic": topic,
                "n_papers": count,
                "evidence": ev,
                "statement": f"{count} retrieved papers are tagged “{topic}”; your manuscript text does not mention it. This may be a gap, or simply out of your scope.",
            })
            rich_gaps.append({
                "gap_title": f"Underexplored topic: {topic}",
                "gap_type": "underexplored_topic",
                "explanation": f"{count} of {len(works)} retrieved papers address “{topic}”, but this concept is not explicitly discussed in your manuscript.",
                "supporting_papers": ev,
                "evidence_passages": [f"Tagged on {w.get('title')} ({w.get('year') or 'n.d.'})" for w in sup],
                "research_opportunity": f"Investigate how “{topic}” connects to your problem formulation or clarify why it is out of scope.",
                "confidence": "medium" if count >= 3 else "low",
                "limitations": "Derived from topic metadata on retrieved papers; does not prove the topic is unaddressed in unretrieved literature.",
                "source_type": "heuristic_candidate_gap",
            })

    # 2. Repeated limitations mentioned by researchers
    if len(limitation_ev) >= 2:
        sup_ev = [_paper_ref(w) for w, _ in limitation_ev[:4]]
        rich_gaps.append({
            "gap_title": "Repeated limitations noted in prior work",
            "gap_type": "repeated_limitation",
            "explanation": f"{len(limitation_ev)} retrieved paper abstracts explicitly note limitations, open challenges, or future work needs.",
            "supporting_papers": sup_ev,
            "evidence_passages": [f"“{s}” — {w.get('title')}" for w, s in limitation_ev[:4]],
            "research_opportunity": "Directly benchmark or design experiments addressing one of these recurring limitations.",
            "confidence": "high" if len(limitation_ev) >= 3 else "medium",
            "limitations": "Extracted from abstract snippets only; full-text limitations sections may differ.",
            "source_type": "heuristic_candidate_gap",
        })

    # 3. Conflicting or mixed findings
    if pos_papers and neg_papers:
        sup = [_paper_ref(pos_papers[0][0]), _paper_ref(neg_papers[0][0])]
        rich_gaps.append({
            "gap_title": "Potentially contrasting findings across retrieved studies",
            "gap_type": "conflicting_findings",
            "explanation": "Some retrieved abstracts report improvements/outperformance while others highlight degradations, inconsistencies, or failure cases.",
            "supporting_papers": sup,
            "evidence_passages": [
                f"Positive claim: “{pos_papers[0][1]}” ({pos_papers[0][0].get('title')})",
                f"Cautionary claim: “{neg_papers[0][1]}” ({neg_papers[0][0].get('title')})",
            ],
            "research_opportunity": "Compare experimental settings and explain under which conditions each outcome holds.",
            "confidence": "low",
            "limitations": "Lexical polarity matching cannot confirm true scientific contradiction; manual reading is required.",
            "source_type": "heuristic_candidate_gap",
        })

    # 4. Missing datasets relative to related work
    missing_ds = [(ds, ps) for ds, ps in dataset_hits.items() if ds.lower() not in mine_text.lower()]
    missing_ds.sort(key=lambda x: -len(x[1]))
    for ds, ps in missing_ds[:2]:
        rich_gaps.append({
            "gap_title": f"Unbenchmarked dataset: {ds}",
            "gap_type": "missing_dataset",
            "explanation": f"{len(ps)} retrieved paper(s) reference the {ds} dataset, which does not appear in your manuscript text.",
            "supporting_papers": [_paper_ref(w) for w in ps[:4]],
            "evidence_passages": [f"Dataset “{ds}” mentioned in {w.get('title')}" for w in ps[:3]],
            "research_opportunity": f"Evaluate generalization on {ds} or justify your choice of alternative datasets.",
            "confidence": "medium" if len(ps) >= 2 else "low",
            "limitations": "Only checks a curated set of common benchmark names inside abstracts/titles.",
            "source_type": "heuristic_candidate_gap",
        })

    # 5. Unexplored methodologies
    missing_methods = [(m, ps) for m, ps in method_hits.items() if m.lower() not in mine_text.lower()]
    missing_methods.sort(key=lambda x: -len(x[1]))
    for m, ps in missing_methods[:2]:
        rich_gaps.append({
            "gap_title": f"Unexplored methodology: {m}",
            "gap_type": "unexplored_methodology",
            "explanation": f"{len(ps)} retrieved study/studies apply {m}, which is not referenced in your manuscript.",
            "supporting_papers": [_paper_ref(w) for w in ps[:4]],
            "evidence_passages": [f"Method “{m}” mentioned in {w.get('title')}" for w in ps[:3]],
            "research_opportunity": f"Consider {m} as a comparative baseline or hybrid component.",
            "confidence": "medium" if len(ps) >= 2 else "low",
            "limitations": "Name-based extraction may miss synonymous techniques or acronyms.",
            "source_type": "heuristic_candidate_gap",
        })

    # 6. Unanswered research questions
    if question_ev:
        rich_gaps.append({
            "gap_title": "Open questions raised in related abstracts",
            "gap_type": "unanswered_question",
            "explanation": f"{len(question_ev)} retrieved paper abstract(s) mention an open question or unclear relationship.",
            "supporting_papers": [_paper_ref(w) for w, _ in question_ev[:3]],
            "evidence_passages": [f"“{s}” — {w.get('title')}" for w, s in question_ev[:3]],
            "research_opportunity": "Frame one of these unresolved questions explicitly in your introduction.",
            "confidence": "low",
            "limitations": "Abstract questions may already be answered in the body of the cited papers.",
            "source_type": "heuristic_candidate_gap",
        })

    # 7. Combination opportunities (two frequent methods not paired together in any single retrieved abstract)
    top_methods = sorted(method_hits.items(), key=lambda x: -len(x[1]))[:4]
    if len(top_methods) >= 2:
        (m1, p1), (m2, p2) = top_methods[0], top_methods[1]
        ids1, ids2 = {w.get("id") for w in p1}, {w.get("id") for w in p2}
        if not (ids1 & ids2):
            rich_gaps.append({
                "gap_title": f"Potential combination: {m1} + {m2}",
                "gap_type": "combination_opportunity",
                "explanation": f"Both {m1} and {m2} appear in your retrieved set, yet no retrieved abstract combines them together.",
                "supporting_papers": [_paper_ref(p1[0]), _paper_ref(p2[0])],
                "evidence_passages": [
                    f"{m1} used in {p1[0].get('title')}",
                    f"{m2} used in {p2[0].get('title')}",
                ],
                "research_opportunity": f"Explore whether integrating {m1} with {m2} addresses tradeoffs seen in either approach alone.",
                "confidence": "low",
                "limitations": "Co-occurrence is checked only across retrieved titles/abstracts.",
                "source_type": "heuristic_candidate_gap",
            })

    # Lexical overlaps (preserved for backward compatibility)
    mine_abs = words((paper.title or "") + " " + (paper.abstract or ""))
    overlaps = []
    for w in works:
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
        "candidate_gaps": legacy_gaps[:6],
        "structured_gaps": rich_gaps[:10],
        "overlaps": overlaps[:6],
        "similarity": similarity,
        "detected_datasets": sorted(dataset_hits.keys()),
        "detected_methods": sorted(method_hits.keys()),
        "n_retrieved": len(works),
        "limits": (
            "Candidate research gaps are heuristic signals derived from retrieved titles, topics, and abstracts. "
            "They are NOT verified research gaps and cannot prove originality. Absence of a match does not prove no prior work exists."
        ),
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
