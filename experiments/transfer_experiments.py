from experiments.e3_universal_refusal import UniversalRefusalExperiment
from experiments.u3b_sycophancy_transfer import UniversalSycophancyExperiment

# the transfer experiment for each behavior; the null and the threshold calibration take --behavior
EXPERIMENTS: dict[str, type[UniversalRefusalExperiment]] = {
    "refusal": UniversalRefusalExperiment,
    "sycophancy": UniversalSycophancyExperiment,
}
BEHAVIORS = list(EXPERIMENTS)
