
def select_features(
    all_features: list[str],
    excluded_feature: str | None = None,
) -> list[str]:


    if excluded_feature is None:
        return all_features.copy()


    if excluded_feature not in all_features:
        raise ValueError("Feature not found")


    return [
        feature
        for feature in all_features
        if feature != excluded_feature
    ]

def generate_ablation_configs(
    features: list[str],
) -> list[dict]:

    experiments = []

    baseline = {
        "excluded_feature": None,
        "selected_features": select_features(features, None),
    }

    experiments.append(baseline)

    for feature in features:
        selected = select_features(features, feature)

        experiment = {
            "excluded_feature": feature,
            "selected_features": selected
        }

        experiments.append(experiment)

    return experiments

