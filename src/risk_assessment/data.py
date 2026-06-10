"""Synthetic data generation for demos and tests.

Produces a realistic-looking general-insurance dataset with correlated risk
factors and a ``had_claim`` label, so the model has a learnable signal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def create_sample_data(num_samples: int = 1000) -> pd.DataFrame:
    """Create realistic sample insurance risk data.

    Args:
        num_samples: Number of policy records to generate.

    Returns:
        A DataFrame with policy features, a binary ``had_claim`` label and a
        ``risk_probability`` reference column.
    """
    np.random.seed(42)

    # Create realistic risk factors
    data = {
        'policy_id': [f'policy_{i:04d}' for i in range(num_samples)],
        'timestamp': pd.date_range('2022-01-01', periods=num_samples, freq='D'),
        'property_age': np.random.randint(1, 100, num_samples),
        'location_risk': np.random.beta(2, 5, num_samples),  # Most locations low risk
        'previous_claims': np.random.poisson(0.3, num_samples),
        'construction_type': np.random.choice(['wood', 'concrete', 'steel', 'brick', 'mixed'],
                                            num_samples, p=[0.3, 0.25, 0.2, 0.15, 0.1]),
        'maintenance_score': np.random.beta(3, 1.5, num_samples),  # Skewed toward better maintenance
        'insured_value': np.random.lognormal(12, 1, num_samples),  # Realistic value distribution
        'business_type': np.random.choice(['residential', 'commercial', 'industrial', 'agricultural'],
                                        num_samples, p=[0.6, 0.25, 0.1, 0.05]),
        'security_score': np.random.beta(2, 2, num_samples),  # Balanced security scores
    }

    df = pd.DataFrame(data)

    # Create realistic risk scores based on features
    risk_factors = (
        (df['property_age'] > 50) * 0.3 +                    # Old properties are riskier
        (df['location_risk'] > 0.7) * 0.4 +                  # High risk locations
        (df['previous_claims'] >= 2) * 0.5 +                 # Multiple previous claims
        (df['construction_type'] == 'wood') * 0.3 +          # Wood construction riskier
        (df['maintenance_score'] < 0.3) * 0.4 +              # Poor maintenance
        (df['security_score'] < 0.2) * 0.3 +                 # Poor security
        (df['business_type'] == 'industrial') * 0.2 +        # Industrial higher risk
        np.random.normal(0, 0.15, num_samples)               # Random noise
    )

    # Convert to probabilities and create binary labels
    probabilities = 1 / (1 + np.exp(-risk_factors))
    df['had_claim'] = (probabilities > 0.5).astype(int)
    df['risk_probability'] = probabilities  # For reference

    return df
