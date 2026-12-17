import numpy as np


def uncertainty_diagnostics(result, scale=1.0):
    fit = result['fit']
    optimality = float(fit.optimality)
    return {
        'method': 'local_1d_bounded_gauss_newton_approximation',
        'score_optimized': False,
        'coverage_calibrated': False,
        'scale': float(scale),
        'numerics': result.get('numerical_diagnostics', {}),
        'measurement_covariance': result.get('measurement_covariance', {}),
        'prior_scale_floor_parameters': [],
        'limitations': ['correlated bounds not jointly integrated',
                        'model discrepancy is not fully represented'],
        'convergence': {
            'success': bool(fit.success),
            'stationary': bool(result.get('numerical_diagnostics', {}).get('locally_stationary', False)),
            'stationarity_method': 'feasible_linearized_step_and_derivative_check',
            'stationary_is_diagnostic_only': True,
            'optimality': optimality if np.isfinite(optimality) else None,
            'status': int(fit.status), 'nfev': int(fit.nfev), 'message': str(fit.message),
        },
    }
