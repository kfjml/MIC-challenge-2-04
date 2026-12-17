import time
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import qmc


def current_objective(spec, rows, pairs, predictor, *, current_noise_sigma=0.0):
    if not np.isfinite(current_noise_sigma) or current_noise_sigma < 0:
        raise ValueError('Added log-current noise must be finite and nonnegative')
    centre = np.array([s[2] for s in spec], float)
    prior = np.array([s[3] for s in spec], float)
    weights = np.array([s[6] for s in spec], float)
    columns = np.array([j for j, s in enumerate(spec)
                        if s[0] in ('c1_lens', 'c2_lens', 'c2_aperture')])
    general = [r for r in rows if r['kind'] == 's0_curr' and r.get('beam_current_A') is not None]
    if len(general) < 2:
        raise ValueError('At least two recorded Stage-0 currents are required')
    values = np.array([r['beam_current_A'] for r in general], float)
    pair_values = np.array([[u['beam_current_A'], d['beam_current_A']] for u, d, _ in pairs], float)
    if np.any(~np.isfinite(values)) or np.any(values <= 0) or np.any(~np.isfinite(pair_values)) or np.any(pair_values <= 0):
        raise ValueError('Recorded currents must be finite and positive')
    sets = [r['setting'] for r in general]
    sets += [u['setting'] for u, _, _ in pairs] + [d['setting'] for _, d, _ in pairs]
    observed = np.log(values)
    ratios = np.log(pair_values[:, 0] / pair_values[:, 1]) if len(pairs) else np.zeros(0)
    ng, npair = len(general), len(pairs)
    current_noise = None
    if current_noise_sigma > 0:
        from pipeline.v2.measurement_covariance import frame_key
        from pipeline.v2.current_measurement_noise import build_added_current_noise
        current_noise = build_added_current_noise(
            [frame_key(row) for row in general],
            [(frame_key(up), frame_key(down)) for up, down, _ in pairs],
            sigma_noise=current_noise_sigma, general_floor=3e-5, pair_floor=5e-6)

    def residual(Z):
        Z = np.atleast_2d(Z)
        full = np.zeros((len(Z), len(spec)))
        full[:, columns] = Z
        pred = predictor(spec, centre + full * prior, sets)
        diff = pred[:, :ng] - observed
        centered = diff - diff.mean(axis=1, keepdims=True)
        pieces = [centered / 3e-5]
        if npair:
            pieces.append((pred[:, ng:ng + npair] - pred[:, ng + npair:] - ratios) / 5e-6)
        if current_noise is not None:
            from pipeline.v2.current_measurement_noise import whiten_current_contrasts
            raw = [centered]
            if npair:
                raw.append(pred[:, ng:ng + npair] - pred[:, ng + npair:] - ratios)
            pieces = [whiten_current_contrasts(np.concatenate(raw, axis=1), current_noise)]
        pieces.append(Z * weights[columns])
        return np.concatenate(pieces, axis=1)

    return residual, columns, ng, npair


def search_upstream(spec, rows, pairs, predictor, *, screen_size=1024, local_starts=8,
                    random_seed=12345, max_nfev=60, branch_labels=None,
                    trigger_on_inadequacy=True, current_noise_sigma=0.0, retry_inadequate=False):
    if screen_size < 1 or screen_size & (screen_size - 1):
        raise ValueError('screen_size must be a positive power of two')
    if not 0 <= local_starts <= screen_size:
        raise ValueError('local_starts must lie between zero and screen_size')
    started = time.monotonic()
    residual, columns, ng, npair = current_objective(
        spec, rows, pairs, predictor, current_noise_sigma=current_noise_sigma)
    lower = np.array([s[4] for s in spec])[columns]
    upper = np.array([s[5] for s in spec])[columns]

    def fit_candidate(initial, index, diff_step=2e-4):
        fit = least_squares(lambda z: residual(z)[0], np.clip(initial, lower + 1e-4, upper - 1e-4),
                            bounds=(lower, upper), diff_step=diff_step, max_nfev=max_nfev)
        r = residual(fit.x)[0]
        return dict(start=index, cost=float(.5 * np.dot(r, r)), z_sub=fit.x.tolist(),
                    success=bool(fit.success), optimality=float(fit.optimality),
                    nfev=int(fit.nfev), status=int(fit.status),
                    current_standardized_rms=float(np.sqrt(np.mean(r[:ng] ** 2))),
                    pair_standardized_rms=float(np.sqrt(np.mean(r[ng:ng + npair] ** 2))) if npair else 0.)

    def adequate(candidate):
        return bool(np.isfinite(candidate['cost']) and candidate['current_standardized_rms'] <= 5
                    and candidate['pair_standardized_rms'] <= 5)

    candidates = [fit_candidate(np.zeros(len(columns)), 0)]
    nominal_adequate = adequate(candidates[0])
    triggered = not (trigger_on_inadequacy and nominal_adequate)
    screen_seconds = 0.
    if triggered:
        screen_started = time.monotonic()
        proposals = qmc.Sobol(len(columns), scramble=True, seed=random_seed).random_base2(int(np.log2(screen_size)))
        proposals = .96 * (lower + (upper - lower) * proposals)
        rr = residual(proposals)
        costs = .5 * np.sum(rr ** 2, axis=1)
        costs[~np.isfinite(costs)] = np.inf
        order = np.argsort(costs, kind='stable')
        chosen = []
        if branch_labels is not None and local_starts >= 2:
            shortlist = order[:min(64, screen_size)]
            labels = branch_labels(proposals[shortlist], columns)
            seen = set()
            for i, label in zip(shortlist, labels):
                label = tuple(np.asarray(label).ravel().tolist())
                if label not in seen and np.isfinite(costs[i]):
                    seen.add(label); chosen.append(int(i))
                    if len(chosen) >= local_starts // 2:
                        break
        for i in order:
            if len(chosen) >= local_starts:
                break
            if int(i) not in chosen and np.isfinite(costs[i]):
                chosen.append(int(i))
        screen_seconds = time.monotonic() - screen_started
        candidates.extend(fit_candidate(proposals[i], index + 1) for index, i in enumerate(chosen))
    finite = [c for c in candidates if np.isfinite(c['cost'])]
    if not finite:
        raise RuntimeError('No finite upstream fit candidate')
    ranked = sorted(finite, key=lambda c: (c['cost'], c['start']))
    selected = ranked[0]


    retry = None
    if retry_inadequate and not nominal_adequate and not adequate(selected):
        refined = fit_candidate(np.array(selected['z_sub']), len(candidates), diff_step=2e-8)
        retry = dict(parent_start=selected['start'], diff_step=2e-8,
                     accepted=adequate(refined) and refined['cost'] <= selected['cost'])
        candidates.append(refined)
        if retry['accepted']:
            selected = refined
            ranked.insert(0, refined)
    clusters = []
    for candidate in ranked:
        if all(np.linalg.norm(np.array(candidate['z_sub']) - c['z_sub']) > .25 for c in clusters):
            clusters.append(candidate)
    z = np.zeros(len(spec)); z[columns] = selected['z_sub']
    return dict(z=z, selected=selected, candidates=candidates, clusters=clusters,
                precision_retry=retry,
                added_current_noise_sigma=float(current_noise_sigma),
                upstream_columns=columns.tolist(), nominal_cost=candidates[0]['cost'],
                screen_size=screen_size, screen_size_evaluated=screen_size if triggered else 0,
                local_starts=len(candidates), random_seed=random_seed,
                screen_seconds=screen_seconds, seconds=time.monotonic() - started,
                nominal_adequate=nominal_adequate, search_triggered=triggered,
                current_gate_passed=adequate(selected), new_acquisitions=0,
                selection='retain_adequate_nominal_else_original_current_search' if trigger_on_inadequacy
                          else 'exhaustive_original_current_objective_plus_prior')


def signed_branch_classifier(spec, rows):
    import numpy as np
    from pipeline.v2 import exact_upstream as eu

    settings = [r['setting'] for r in rows if r['kind'] == 's0_curr'
                and abs(r['setting']['lens']['c1_lens'] - .4) < 1e-12]
    centre, prior = np.array([s[2] for s in spec]), np.array([s[3] for s in spec])
    def labels(Z, columns):
        full = np.zeros((len(Z), len(spec))); full[:, columns] = Z
        L, _, ap, _ = eu.encode_LD_batch(spec, centre + full * prior, settings)
        signs = [np.sign(eu._hybrid_480_one(lens, eu.PHI0, eu.STEPS, eu.Z_CUT,
                    eu._RB_CUT, eu._RBP_CUT, z, eu.C2_NOM, .12, 32., .018)) for lens, z in zip(L, ap)]
        return np.asarray(signs).reshape(len(Z), len(settings))
    return labels if settings else None
