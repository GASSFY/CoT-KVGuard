"""Case-study interpretation boundary and graded-evidence vocabulary.

This round measures GT-prefix teacher-forced counterfactual replay:
  P_exp(y_t | y_<t^BF16, x)
It does NOT equal online autoregressive behavior:
  P_exp(y_t | y_<t^exp, x)
"""
from __future__ import annotations

CASE_IDS = (3, 4, 17, 19)
CORE_IDS = (4, 19)
CONTROL_IDS = (3, 17)
CASE_EXPS = ("BF16", "K-only", "V-only", "Full")

PROBLEM_ROLES = {
    3: {
        "role": "reverse_control",
        "online_anchor": "K-only hit_cap; V/Full correct (16)",
        "tf_can_answer": (
            "Whether K-only shows local prediction distortion on the BF16-correct trajectory "
            "that may relate to later divergence; NOT an explanation of the online long generation."
        ),
        "forbidden_claim": "Do not claim TF explains K-only hit_cap / verbosity.",
    },
    4: {
        "role": "core_case",
        "online_anchor": "K-only wrong boxed 33; V/Full correct 117",
        "tf_can_answer": "Conditional logit/attention perturbation near parameterization branch choice.",
        "forbidden_claim": None,
    },
    17: {
        "role": "reverse_control",
        "online_anchor": "V-only hit_cap; K/Full correct (49)",
        "tf_can_answer": (
            "Whether V-only shows local prediction distortion on the BF16-correct trajectory; "
            "NOT an explanation of the online correction loop."
        ),
        "forbidden_claim": "Do not claim TF explains V-only hit_cap / correction loops.",
    },
    19: {
        "role": "core_case",
        "online_anchor": "K-only wrong boxed 1955; V/Full correct 106",
        "tf_can_answer": "Conditional perturbation near intermediate product / telescoping steps.",
        "forbidden_claim": None,
    },
}

INTERPRETATION_BOUNDARY = {
    "study_type": "gt_prefix_teacher_forced_counterfactual_replay",
    "measures": "P_exp(y_t | y_<t^BF16, x)",
    "does_not_measure": "P_exp(y_t | y_<t^exp, x)",
    "causal_chain_covered": [
        "KV quantization intervention",
        "Direct vs Propagated attention effects",
        "Local predictive distribution shift",
    ],
    "causal_chain_dotted_only": [
        "Online autoregressive behavior change (use existing online samples as anchors only)",
    ],
    "map_freeze": "teacher_forced_q_stats_shared_across_exps",
    "map_freeze_disclaimer": (
        "Q statistics are teacher-forced on the BF16 GT prefix; "
        "do not report as validated online deployment gains."
    ),
    "long_range_attn_recall_definition": (
        "Overlap mass / BF16 mass on BF16 top-5% long-range attention positions "
        "(key>=sink and distance>512). This is BF16 high-attention mass retention, "
        "NOT semantic retrieval accuracy."
    ),
    "flip_definition": "Flip_t = 1[argmax P_exp,t != argmax P_BF16,t]",
    "exploratory": True,
    "n_problems": 4,
    "post_hoc_selected": True,
    "not_independent_statistical_validation": True,
}

GRADED_EVIDENCE = [
    {
        "evidence": "K-only P99 KL higher than V-only",
        "allowed_claim": "K has stronger tail predictive perturbation",
    },
    {
        "evidence": "K-only first_top1_flip earlier AND larger logit-margin change",
        "allowed_claim": "K alters local predictive decisions earlier",
    },
    {
        "evidence": "K-only logit anomaly coincides with Direct-K attention shift",
        "allowed_claim": "Supports direct retrieval-perturbation explanation",
    },
    {
        "evidence": "Only Propagated attention changes (Direct null)",
        "allowed_claim": "Cross-layer propagation present; cannot attribute to direct K retrieval alone",
    },
    {
        "evidence": "GT token NLL/rank worsens inside core semantic spans (4/19)",
        "allowed_claim": "Conditional support for the correct trajectory is weakened at key reasoning stages",
    },
    {
        "evidence": "No clear metric differences",
        "allowed_claim": "Current mechanism hypothesis unsupported",
    },
]

SPAN_LABELS = (
    "parameterization_choice",
    "condition_retrieval",
    "intermediate_computation",
    "final_convergence",
    "other",
)


def build_run_meta(**extra) -> dict:
    meta = {
        **INTERPRETATION_BOUNDARY,
        "case_ids": list(CASE_IDS),
        "core_ids": list(CORE_IDS),
        "control_ids": list(CONTROL_IDS),
        "exps": list(CASE_EXPS),
        "problem_roles": {str(k): v for k, v in PROBLEM_ROLES.items()},
        "graded_evidence": GRADED_EVIDENCE,
    }
    meta.update(extra)
    return meta
