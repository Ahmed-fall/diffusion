"""Paper experiment pipeline for diffRes (see records/paper_plan.md and WORKSTATION.md).

Every stage is resumable: outputs are written once and skipped when present.
Run stages through ``python -m paper.run <stage> --config configs/paper/<profile>.yaml``.
"""
