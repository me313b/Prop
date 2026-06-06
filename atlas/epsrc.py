"""EPSRC / UKRI Funding Service domain constants.

These reflect the harmonised core assessment criteria and the standard submission
components. Word limits and exact question sets vary per opportunity, so these are
sensible defaults the template editor and pre-flight tell you to verify against the
specific call.
"""

# Harmonised core assessment criteria (applicant-led UKRI opportunities)
EPSRC_CRITERIA = [
    "Vision", "Approach", "Applicant and team capability to deliver",
    "Resources justification", "Ethics and Responsible Research and Innovation",
]

# Standard submission components beyond the narrative
COMPONENT_DEFS = {
    "justification_of_resources": "Justification of Resources",
    "data_management_plan": "Data Management Plan",
    "workplan_gantt": "Work plan & milestones",
    "track_record": "Applicant & team capability",
}

# Component-specific drafting guidance
COMPONENT_GUIDANCE = {
    "justification_of_resources":
        "Write a resources justification narrative without preparing or managing the budget. "
        "Explain the non-cost rationale for the resources needed: staff roles and effort, "
        "facilities, equipment access, travel purpose, and why each resource is necessary. "
        "Formal costing and amounts are handled separately in UCL Worktribe.",
    "data_management_plan":
        "Write a Data Management Plan to UKRI expectations: what data will be created, "
        "standards/formats, storage and security, sharing and access, preservation timescales, "
        "and any ethical/IP constraints on sharing.",
    "workplan_gantt":
        "Describe the work programme: work packages mapped to the objectives, milestones and "
        "deliverables, dependencies and a critical path, and how risks are managed. Describe a "
        "Gantt structure in text (no images).",
    "track_record":
        "Write the 'Applicant and team capability to deliver' narrative: relevant expertise, "
        "track record proportionate to career stage, environment and support, and why this team "
        "can deliver this project.",
}

# Full economic cost categories (for the Justification of Resources)
FEC_CATEGORIES = [
    "Directly incurred — staff",
    "Directly incurred — travel & subsistence",
    "Directly incurred — equipment",
    "Directly incurred — other",
    "Directly allocated — investigators",
    "Directly allocated — estates",
    "Directly allocated — other",
    "Exceptions — equipment (>£10k)",
    "Exceptions — other",
]

# Static eligibility / remit reminders surfaced in pre-flight (verify against the call)
ELIGIBILITY_REMINDERS = [
    "Confirm the project is within EPSRC's remit (engineering & physical sciences) rather than "
    "another council's.",
    "Holders of postdoctoral-level fellowships are generally not eligible to apply for a grant.",
    "Uninvited resubmissions of previously submitted projects are not accepted.",
    "References go inline in the relevant section as (Author, Year); do NOT add web links to "
    "extend the application — assessors are not required to follow links.",
    "Submission is via your research office through the UKRI Funding Service — allow time for "
    "internal checks.",
    "Verify each section's word limit against your specific opportunity's published guidance.",
]
