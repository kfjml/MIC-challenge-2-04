"""Passive measured-feature diagnostics for future L3 archives; never fit weights."""
from pipeline.v2.current_grid import diagnose_stage0
from pipeline.v2.gun_model_validation import gun_consistency_diagnostic
from pipeline.v2.gun_phase import isolated_pairs, rectangular_closure, relative_phase


def physics_feature_diagnostics(current_rows, gun_rows):
    try:
        grid = diagnose_stage0(current_rows)
    except ValueError as exc:
        grid = dict(available=False, reason=str(exc), hard_constraint_applied=False)
    features = isolated_pairs(gun_rows)
    reference = features.get((0., 0.))
    phases = []
    for (c1, c2), feature in sorted(features.items()):
        phases.append(dict(c1=c1, c2=c2, **feature,
                           relative_phase_deg=relative_phase(feature, reference) if reference else None))
    return dict(current_grid=grid, gun_consistency=gun_consistency_diagnostic(gun_rows), gun_phase=dict(features=phases, **rectangular_closure(features)),
                affects_fit=False, acquisition_requests=0,
                limitation='conditional features; neither branch proof nor extra independent observations')
