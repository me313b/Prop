"""
Built-in templates — accurately matched to the EPSRC standard research grant
(responsive mode, Nov 2023) on the UKRI Funding Service.

Source: EPSRC standard research grant, Nov 2023 (responsive mode), UKRI.
Key structural facts from the official guidance:
  - Summary: 550 words (text box, plain English, may be made public).
  - Thematic area alignment: 1 word (letter A–J).
  - Vision and Approach: ONE combined PDF upload, max 6 sides A4 (Arial 11pt,
    single spaced, 2cm margins), PLUS 1 additional page for diagrammatic Gantt.
    Both Vision and Approach go into this document. We keep them as two drafting
    subsections and combine them at export.
  - Capability: 1,500 words (1,000 R4RI modules + 500 Additions).
  - References: 1,000 words. ALL references go here, not in other sections.
  - Resources justification: 1,000 words (formal costing handled separately).
  - Ethics and RRI: 500 words.
  - Facilities: 250 words.
  - Sensitive information: 1 word (Yes / No).
  - Project partners: structured form (not a text section).

Assessment criteria: Vision · Approach · Capability to deliver ·
                     Resources · Ethics and RRI.

Formal budget/costing is handled outside ATLAS, e.g. through UCL Worktribe.
"""
from __future__ import annotations

from .models import Template, TemplateSection

# canonical information keys
INFO_KEYS = {
    # core EPSRC keys
    "topic": "Topic & working title",
    "novelty": "Novelty & step-change",
    "background": "Background & current limitations",
    "objectives": "Hypothesis, aim & objectives",
    "methodology": "Methodology & approach",
    "workplan": "Work programme & management",
    "impact": "Impact, applications & beneficiaries",
    "national_importance": "National importance / strategic fit",
    "track_record": "Track record & team",
    "risks": "Risks & mitigation",
    "ethics_rri": "Ethics & responsible research and innovation",
    "resources_costs": "Resources, facilities & justification",
    "data_management": "Data management",
    "references": "References (all go here, not in other sections)",
    # EPSRC-specific
    "summary_plain": "Plain-language summary (public-facing, 550 words)",
    "thematic_area": "Thematic area letter (A=AI, B=digital security, C=energy, "
                     "D=engineering, E=healthcare, F=ICT, G=manufacturing, "
                     "H=maths, I=physical sciences, J=quantum)",
    "r4ri": "R4RI capability evidence (ideas/tools/knowledge · developing others · "
            "wider community · societal benefit)",
    "facilities": "Facilities & specialist equipment required",
    "outputs": "Expected outputs & dissemination",
}


def _ts(tid, number, title, purpose, guidance, keys, word_limit=0, focus=""):
    return TemplateSection(id=tid, number=number, title=title, purpose=purpose,
                           drafting_guidance=guidance, source_keys=keys,
                           word_limit=word_limit, assessment_focus=focus)


def builtin_templates() -> list[Template]:
    epsrc = Template(
        id="tpl_builtin_epsrc",
        name="EPSRC standard research grant (responsive mode, Nov 2023)",
        builtin=True,
        description=(
            "Accurately matched to the UKRI Funding Service structure for the EPSRC "
            "standard research grant (responsive mode, Nov 2023). "
            "Vision and Approach are kept as separate drafting sections but are combined "
            "into a single 6-page PDF for submission. Word limits are per the official "
            "guidance — verify against your specific opportunity."
        ),
        style_notes=(
            "Evidence-led, ambitious, specific. Impact and national importance are woven "
            "into Vision (there is no separate impact section). Cite inline as "
            "(Author, Year); include all references in the References section, not inline. "
            "No hyperlinks — use DOIs. Never reproduce source text verbatim. "
            "Vision and Approach together must fit 6 sides A4 (Arial 11pt, 2cm margins, "
            "single spaced) — roughly 3,000–4,000 words total, with space for figures. "
            "Capability uses R4RI module headings; avoid CV-list style."
        ),
        sections=[
            # ----------------------------------------------------------------
            # 1. Summary (text box — plain English, may be published)
            # ----------------------------------------------------------------
            _ts("ts_eps_summary", "0", "Summary (plain English, 550 words)",
                "Public-facing summary: context, challenge, aims, benefits.",
                "Write for an intelligent non-specialist — policymaker, journalist, MP. "
                "This text may be published on the UKRI website.\n\n"
                "Answer these four questions in order, using plain sentences (no bullet points, "
                "no sub-headings):\n"
                "1. WHY NOW? What is the real-world problem or opportunity — in one sentence "
                "a non-expert can visualise?\n"
                "2. WHAT? What will you actually do, and what is genuinely new or different "
                "about this approach vs what already exists?\n"
                "3. WHO BENEFITS? Name specific sectors, communities or end-users — not "
                "vague 'society'. Quantify impact where possible.\n"
                "4. UK RELEVANCE? Why does this matter for the UK specifically — link to a "
                "real UK sector need, industrial strength, or EPSRC strategic priority.\n\n"
                "HARD RULES: no jargon, no acronyms without expansion, no passive voice, "
                "no phrases like 'this project will investigate' — state what you will "
                "achieve. Stay under 550 words. First sentence must hook the reader.",
                ["topic", "objectives", "impact", "national_importance", "summary_plain"],
                word_limit=550,
                focus="Plain English; context, challenge, aims, benefits; public-facing"),

            # ----------------------------------------------------------------
            # 2. Thematic area alignment (1-word text box: letter A-J)
            # ----------------------------------------------------------------
            _ts("ts_eps_theme", "0b", "Thematic area alignment (1 word: letter A–J)",
                "Single letter indicating the EPSRC thematic area.",
                "Enter ONE letter: A=AI, B=digital security, C=energy and decarbonisation, "
                "D=engineering, E=healthcare technologies, F=ICT, G=manufacturing, "
                "H=mathematical sciences, I=physical sciences, J=quantum technologies. "
                "For critical technologies signpost, add '1' after the letter (no space). "
                "This is for administrative routing only — EPSRC may override.",
                ["thematic_area"],
                word_limit=1,
                focus="Single thematic area letter (administrative routing)"),

            # ----------------------------------------------------------------
            # 3. Vision (part of 6-page V&A PDF — combined with Approach)
            # ----------------------------------------------------------------
            _ts("ts_eps_vision", "1", "Vision  ⟵ part of the 6-page PDF upload",
                "Quality, importance, timeliness, impact, national importance, beneficiaries.",
                "EPSRC reviewers score this on: quality/importance, timeliness, impact, "
                "national importance. Every paragraph should address at least one criterion "
                "with specific evidence — not assertions.\n\n"
                "STRUCTURE (suggested — adapt to your project):\n"
                "• OPENING (2–3 sentences): State the central challenge and your proposed "
                "advance in the same breath. Make the step-change concrete: 'Current X "
                "cannot do Y because Z — we will overcome this by…'\n"
                "• THE PROBLEM (cite evidence): What is the fundamental gap? Why have "
                "previous approaches failed or been insufficient? Cite specific papers "
                "and known limits — not vague 'it is well known that'.\n"
                "• YOUR ADVANCE: What is the specific new idea, hypothesis or approach? "
                "Why is it novel? Be falsifiable — state what you will prove or disprove.\n"
                "• TIMELINESS: Why is this the right moment? New capability, new data, "
                "converging technologies, a policy window — name it specifically.\n"
                "• IMPACT & NATIONAL IMPORTANCE: Who are the direct beneficiaries (name "
                "sectors, organisations, user communities)? What will they do differently "
                "as a result? Link explicitly to EPSRC's current strategic priorities and "
                "UK industrial/societal need.\n\n"
                "RULES: No vague adjectives ('world-leading', 'transformative') without "
                "evidence. No passive voice. Vision + Approach together ≤ 6 sides A4 — "
                "aim for ~1,200–1,500 words in Vision, leaving room for Approach and figures.",
                ["topic", "novelty", "objectives", "impact", "national_importance", "background"],
                word_limit=1500,
                focus="Quality · importance · timeliness · impact · national importance · beneficiaries"),

            # ----------------------------------------------------------------
            # 4. Approach (part of 6-page V&A PDF — combined with Vision)
            # ----------------------------------------------------------------
            _ts("ts_eps_approach", "2", "Approach  ⟵ part of the 6-page PDF upload",
                "Methodology, feasibility, risks, research environment, work plan.",
                "EPSRC reviewers score this on: suitability of approach, feasibility, "
                "risk management, use of environment, plan for impact translation.\n\n"
                "STRUCTURE:\n"
                "• METHODOLOGY (largest block): Describe each work package or phase. "
                "For each: what will you do, what techniques/methods, why this approach "
                "over alternatives, what are the success criteria? Be specific enough that "
                "a reviewer in the field can judge if it will work.\n"
                "• FEASIBILITY & PRELIMINARY WORK: What evidence do you already have that "
                "the core idea is sound? Cite your own preliminary data, pilot experiments, "
                "or prior publications directly. 'We have demonstrated X in [your paper]' "
                "is stronger than 'It is possible to achieve X'.\n"
                "• RISKS & MITIGATION: Identify the 3–5 highest-risk technical steps. "
                "For each: what could go wrong, what is the contingency? Reviewers distrust "
                "proposals with no risks — it signals poor planning.\n"
                "• RESEARCH ENVIRONMENT: What specific facilities, equipment, collaborators "
                "or industrial access make YOUR lab/team the right place to do this? "
                "Name equipment, unique datasets, access agreements.\n"
                "• WORK PLAN: Summarise the timeline in text (Gantt chart is on the "
                "additional page). State months, milestones, and who does what.\n"
                "• TRANSLATION TO IMPACT: How will outputs move towards use — publications, "
                "datasets, software, standard-setting, industry collaboration?\n\n"
                "RULES: Vision + Approach combined ≤ 6 sides A4. Keep Approach to "
                "~1,200–1,800 words. Reference only key papers — all full refs go in the "
                "References section, not here.",
                ["methodology", "workplan", "risks", "data_management", "outputs"],
                word_limit=2000,
                focus="Feasibility · methodology · risks · environment · work plan · outputs"),

            # ----------------------------------------------------------------
            # 5. Applicant and team capability to deliver (R4RI format)
            # ----------------------------------------------------------------
            _ts("ts_eps_capability", "3", "Applicant and team capability to deliver",
                "R4RI format: why you and your team can deliver this work.",
                "USE EXACTLY the four R4RI headings below — EPSRC requires them verbatim. "
                "1,000 words total across all four modules. Select contributions that "
                "specifically evidence ability to deliver THIS project.\n\n"
                "HEADING 1 — Contributions to the generation of new ideas, tools, "
                "methodologies, or knowledge:\n"
                "→ Highlight publications, patents, or methods directly relevant to this "
                "proposal's techniques. Show you have generated the ideas needed.\n\n"
                "HEADING 2 — The development of others and maintenance of effective working "
                "relationships:\n"
                "→ PhD students supervised (and outcomes), postdoc mentoring, industrial "
                "partnerships. Demonstrates you can manage the team for this project.\n\n"
                "HEADING 3 — Contributions to the wider research and innovation community:\n"
                "→ Journal editing, conference organising, grant panels, standard-setting. "
                "Signals standing in the field.\n\n"
                "HEADING 4 — Contributions to broader research or innovation users and "
                "audiences and towards wider societal benefit:\n"
                "→ Industry engagement, policy impact, public engagement, knowledge "
                "transfer. Directly connects to impact planned in this proposal.\n\n"
                "ADDITIONS (optional, up to 500 words): Contextual factors that affected "
                "your track record — career breaks, COVID, health, caring. NOT extra "
                "achievements. Only include if genuinely relevant.\n\n"
                "RULES: Write as flowing narrative, not bullet points or a CV list. "
                "Cover the whole team — PI and Co-Is each under relevant headings. "
                "Proportionate to career stage — an ECR should show trajectory, not "
                "volume. No hyperlinks.",
                ["track_record", "r4ri"],
                word_limit=1500,
                focus="R4RI capability: 1,000w modules + 500w additions · career-stage proportionate"),

            # ----------------------------------------------------------------
            # 6. References (1,000 words — ALL refs go here)
            # ----------------------------------------------------------------
            _ts("ts_eps_refs", "4", "References",
                "All references used in the application go here, not in other sections.",
                "List ALL references cited anywhere in the application. "
                "Do NOT include references in the Vision and Approach sections — "
                "they must appear here only. "
                "Use a consistent citation style. Do not use hyperlinks; use persistent "
                "identifiers (DOIs) where available. "
                "1,000-word limit. Do not include any other information in this section.",
                ["references"],
                word_limit=1000,
                focus="All references; no hyperlinks; DOIs preferred; no other content"),

            # ----------------------------------------------------------------
            # 7. Resources justification (1,000 words)
            # ----------------------------------------------------------------
            _ts("ts_eps_resources", "5", "Resources justification",
                "Justify the resources needed; formal costing is handled outside ATLAS.",
                "Justify WHY each resource is necessary for the science — not just what "
                "it costs. Reviewers check: is this justified by the work plan? Is anything "
                "missing that would make the project undeliverable?\n\n"
                "COVER IN ORDER:\n"
                "• PROJECT STAFF: For each person (PI, Co-I, PDRA, technician), state their "
                "role and what specific tasks they will perform. Justify FTE — e.g. '0.5 FTE "
                "PDRA for 24 months to conduct WP2 electrochemical synthesis, requiring "
                "specialist expertise in X'. Never just say 'to support the project'.\n"
                "• EQUIPMENT & INFRASTRUCTURE: For any equipment above a de minimis threshold, "
                "explain why it is essential (not merely convenient), why existing equipment "
                "cannot be used, and whether access is confirmed. Quote specifications if "
                "relevant.\n"
                "• SPECIALIST FACILITIES: If using EPSRC/national facilities, confirm prior "
                "agreement. If using institutional facilities, confirm availability and access.\n"
                "• TRAVEL & COLLABORATION: Justify any substantial travel — name conferences, "
                "partner sites, and why in-person interaction is necessary for the work.\n"
                "• CONSUMABLES & OTHER: Justify technically non-obvious items. Generic "
                "'lab consumables' without context is a red flag.\n\n"
                "DO NOT include amounts, rates, or FEC calculations — those go in Worktribe. "
                "DO NOT list resources without justifying why each is needed for the science.",
                ["resources_costs"],
                word_limit=1000,
                focus="Justify resources without budget figures; staff · facilities · equipment access · travel rationale"),

            # ----------------------------------------------------------------
            # 8. Ethics and responsible research and innovation (500 words)
            # ----------------------------------------------------------------
            _ts("ts_eps_ethics", "6", "Ethics and responsible research and innovation (RRI)",
                "Identify and address ethical or RRI implications.",
                "EPSRC expects a substantive, project-specific response — not a boilerplate "
                "'no ethical issues' statement. Reviewers penalise vague or dismissive answers.\n\n"
                "STEP 1 — IDENTIFY relevant considerations for THIS specific project:\n"
                "• Data: Will you collect, process or share personal data? GDPR implications?\n"
                "• Human participants: Surveys, interviews, patient data, clinical samples?\n"
                "• Animal use: Any animal experiments or tissue?\n"
                "• Dual-use / misuse risk: Could outputs be misused? (AI, security, sensors…)\n"
                "• Environmental: Field work, hazardous materials, emissions?\n"
                "• Societal bias: Could AI models, datasets, or recommendations embed bias?\n"
                "• Equity of access: Will outputs be accessible to all who need them?\n"
                "• Workforce/displacement: Could the technology displace workers or skills?\n\n"
                "STEP 2 — For each issue you identify, state HOW you will manage it: "
                "ethics board approval, data management plan, bias audits, open licensing, "
                "stakeholder engagement, etc.\n\n"
                "STEP 3 — If a category genuinely does not apply, say so briefly and why "
                "(e.g. 'No human participants — all data is publicly available machine logs'). "
                "Do not omit categories without explanation.\n\n"
                "RULES: Be specific to your project — generic statements score poorly. "
                "500-word hard limit. Images may be included (JPEG/PNG/GIF/BMP/WEBP, <5MB).",
                ["ethics_rri"],
                word_limit=500,
                focus="Identify ethical/RRI considerations and management; explain if none apply"),

            # ----------------------------------------------------------------
            # 9. Facilities (250 words)
            # ----------------------------------------------------------------
            _ts("ts_eps_facilities", "7", "Facilities (250 words)",
                "Does the research require a specialist facility?",
                "If your research requires a facility from EPSRC's facility list: "
                "name the facility (copy and paste from the EPSRC facility information "
                "list), proposed usage, and confirm prior agreement. "
                "If no facility is needed, state this clearly. "
                "Ensure you have prior agreement before submitting so the facility "
                "will support the project if funded.",
                ["facilities"],
                word_limit=250,
                focus="Named facility · proposed usage · confirmed agreement · or no facility needed"),
        ],
    )
    return [epsrc]
